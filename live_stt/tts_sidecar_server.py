"""Standalone loopback HTTP sidecar server for GPU TTS plugins (LS-21).

Spawned inside an engine's isolated virtualenv by ``live_stt/tts_sidecar.py``:

    <venv>/bin/python -u /app/live_stt/tts_sidecar_server.py \\
        --engine qwen3_tts --model-key qwen3-tts-1.7b \\
        --hf-repo Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \\
        --port 12345 --models-dir /models --device cuda

Intentionally imports ONLY Python stdlib plus the requested plugin file (via
``importlib.util.spec_from_file_location``) so it never pulls in the host
server's ``grpc``/``pydantic`` packages or collides with the engine venv's
pinned ML dependency tree.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any


def _load_plugin(engine: str) -> Any:
    plugins_dir = Path(__file__).resolve().parent / "tts_plugins"
    # Ensure sibling live_stt.tts_plugins.base import resolves without importing
    # the top-level live_stt package's heavy host dependencies.
    repo_root = str(plugins_dir.parent.parent)
    if repo_root not in sys.path:
        sys.path.append(repo_root)

    plugin_file = plugins_dir / f"{engine}.py"
    if not plugin_file.is_file():
        raise RuntimeError(f"TTS plugin file not found for engine {engine!r}: {plugin_file}")

    spec = importlib.util.spec_from_file_location(f"live_stt.tts_plugins.{engine}", plugin_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load plugin spec from {plugin_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.create_plugin()


def _install_sigterm_handler() -> None:
    def _on_term(_signum: int, _frame: Any) -> None:
        # Fast exit on SIGTERM guarantees OS-level VRAM reclamation in < 1 s
        # for both idle unload and live-call preemption (LS-19 / LS-21).
        os._exit(0)

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)


def main() -> None:
    _install_sigterm_handler()

    parser = argparse.ArgumentParser(description="Isolated loopback HTTP sidecar for GPU TTS")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--hf-repo", required=True)
    parser.add_argument("--secondary-hf-repo", default="")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--models-dir", default="/models")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--options-json", default="{}")
    args = parser.parse_args()

    try:
        options = json.loads(args.options_json) if args.options_json else {}
    except Exception:
        options = {}

    state: dict[str, Any] = {
        "ready": False,
        "load_error": None,
        "requests_served": 0,
        "plugin": None,
    }
    synth_lock = threading.Lock()

    def _loader() -> None:
        try:
            plugin = _load_plugin(args.engine)
            plugin.load(
                model_key=args.model_key,
                hf_repo_id=args.hf_repo,
                secondary_hf_repo_id=args.secondary_hf_repo or None,
                models_dir=args.models_dir,
                device=args.device,
                options=options,
            )
            state["plugin"] = plugin
            state["ready"] = True
        except Exception as exc:
            state["load_error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            print(f"[tts_sidecar_server] load failed: {state['load_error']}", file=sys.stderr, flush=True)

    loader_thread = threading.Thread(target=_loader, daemon=True)
    loader_thread.start()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/ready":
                if state["load_error"] is not None:
                    self._send_json(500, {"ready": False, "error": state["load_error"]})
                    return
                if not state["ready"] or state["plugin"] is None:
                    self._send_json(503, {"ready": False, "state": "loading"})
                    return
                plugin = state["plugin"]
                self._send_json(
                    200,
                    {
                        "ready": True,
                        "engine": args.engine,
                        "model_key": args.model_key,
                        "sample_rate": int(plugin.sample_rate),
                        "vram_mb": plugin.current_vram_mb(),
                        "pid": os.getpid(),
                    },
                )
            elif self.path == "/health":
                plugin = state["plugin"]
                self._send_json(
                    200,
                    {
                        "ok": bool(state["ready"]),
                        "pid": os.getpid(),
                        "requests_served": state["requests_served"],
                        "vram_mb": plugin.current_vram_mb() if plugin is not None else None,
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not state["ready"] or state["plugin"] is None:
                self._send_json(503, {"error": state["load_error"] or "sidecar is still loading"})
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return

            plugin = state["plugin"]
            if self.path == "/synthesize":
                stream = bool(req.get("stream", False))
                with synth_lock:
                    try:
                        if stream:
                            self.close_connection = True
                            self.send_response(200)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("X-Sample-Rate", str(int(plugin.sample_rate)))
                            self.end_headers()
                            for chunk in plugin.synthesize_single_stream(
                                text=str(req.get("text", "")),
                                voice=str(req.get("voice", "")),
                                voice_clip_path=req.get("voice_clip_path"),
                                voice_clip_transcript=req.get("voice_clip_transcript"),
                                instructions=req.get("instructions"),
                                language=req.get("language"),
                                speed=float(req.get("speed", 1.0)),
                            ):
                                if chunk:
                                    self.wfile.write(chunk)
                                    self.wfile.flush()
                            state["requests_served"] += 1
                            return

                        pcm = plugin.synthesize_single(
                            text=str(req.get("text", "")),
                            voice=str(req.get("voice", "")),
                            voice_clip_path=req.get("voice_clip_path"),
                            voice_clip_transcript=req.get("voice_clip_transcript"),
                            instructions=req.get("instructions"),
                            language=req.get("language"),
                            speed=float(req.get("speed", 1.0)),
                        )
                        state["requests_served"] += 1
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    except Exception as exc:
                        print(f"[tts_sidecar_server] synthesize failed: {exc}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
                        self._send_json(500, {"error": str(exc)})
                        return

                sr = int(plugin.sample_rate)
                dur_ms = int(round((len(pcm) // 2) * 1000 / float(sr))) if sr > 0 else 0
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm)))
                self.send_header("X-Sample-Rate", str(sr))
                self.send_header("X-Audio-Duration-Ms", str(dur_ms))
                vram_mb = plugin.current_vram_mb()
                if vram_mb is not None:
                    self.send_header("X-Sidecar-Vram-Mb", str(vram_mb))
                self.end_headers()
                self.wfile.write(pcm)

            elif self.path == "/synthesize_dialogue":
                with synth_lock:
                    try:
                        pcm = plugin.synthesize_dialogue(
                            speakers=list(req.get("speakers") or []),
                            turns=list(req.get("turns") or []),
                            instructions=req.get("instructions"),
                        )
                        state["requests_served"] += 1
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    except Exception as exc:
                        print(f"[tts_sidecar_server] dialogue failed: {exc}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
                        self._send_json(500, {"error": str(exc)})
                        return

                sr = int(plugin.sample_rate)
                dur_ms = int(round((len(pcm) // 2) * 1000 / float(sr))) if sr > 0 else 0
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm)))
                self.send_header("X-Sample-Rate", str(sr))
                self.send_header("X-Audio-Duration-Ms", str(dur_ms))
                vram_mb = plugin.current_vram_mb()
                if vram_mb is not None:
                    self.send_header("X-Sidecar-Vram-Mb", str(vram_mb))
                self.end_headers()
                self.wfile.write(pcm)
            else:
                self._send_json(404, {"error": "not found"})

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
