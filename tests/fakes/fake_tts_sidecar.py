"""Stand-in for ``live_stt/tts_sidecar_server.py`` (LS-21) -- a real subprocess
speaking the real loopback HTTP sidecar protocol on 127.0.0.1, with no GPU, no
PyTorch, and no model weights.

Accepts the exact CLI arguments ``live_stt/tts_sidecar.py`` builds:
  --engine ... --model-key ... --hf-repo ... --secondary-hf-repo ...
  --port N --models-dir ... --device cuda --options-json {...}

Serves:
  GET  /ready
  GET  /health
  POST /synthesize          (stream=false -> audio/pcm + X-Sample-Rate + X-Sidecar-Vram-Mb;
                             stream=true  -> multi-chunk raw PCM flush)
  POST /synthesize_dialogue (-> audio/pcm + X-Sample-Rate + X-Sidecar-Vram-Mb)

Behaviour knobs (environment variables):
  FAKE_TTS_LOG               append one JSON line per event (start/ready/synth/dialogue/term)
  FAKE_TTS_READY_DELAY       seconds before /ready reports ready (default 0.05)
  FAKE_TTS_SYNTH_DELAY       seconds each synth/dialogue request takes (default 0.0)
  FAKE_TTS_STUBBORN_SIGTERM  "1": defer SIGTERM while a request is in flight (models a busy
                             CUDA kernel so preemption must escalate to SIGKILL)
  FAKE_TTS_CRASH_ON_SYNTH    "1": exit(1) immediately when a synth/dialogue request arrives
  FAKE_TTS_CRASH_ONCE_FILE   if set and file does not exist yet: touch it and exit(1) on first synth
  FAKE_TTS_EXIT_BEFORE_READY "1": exit(3) immediately at startup
  FAKE_TTS_VRAM_MB           VRAM reported in /ready and X-Sidecar-Vram-Mb (default 8500)
  FAKE_TTS_SAMPLE_RATE       override output sample rate (default 44100 for dia, else 24000)
  FAKE_TTS_AUDIO_MS          synthetic PCM duration per request in ms (default 400)
  FAKE_TTS_BAD_REQUEST_TEXT  substring in text/turns that triggers HTTP 400
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STARTED = time.monotonic()
_busy = 0
_term_pending = False
_busy_lock = threading.Lock()
_log_lock = threading.Lock()
LOG_PATH = os.environ.get("FAKE_TTS_LOG")


def _log(event: dict) -> None:
    if not LOG_PATH:
        return
    rec = {"pid": os.getpid(), "ts": round(time.time(), 4), **event}
    with _log_lock, open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_i(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _make_pcm(sample_rate: int, duration_ms: int, freq_hz: float = 220.0) -> bytes:
    n_samples = max(240, int(sample_rate * max(50, duration_ms) / 1000.0))
    # Fast deterministic 16-bit PCM sine wave (pure stdlib, no numpy needed).
    step = 2.0 * math.pi * freq_hz / sample_rate
    samples = [int(4000 * math.sin(i * step)) for i in range(n_samples)]
    return struct.pack(f"<{n_samples}h", *samples)


def _maybe_crash() -> None:
    if os.environ.get("FAKE_TTS_CRASH_ON_SYNTH") == "1":
        _log({"event": "crash"})
        os._exit(1)
    once_file = os.environ.get("FAKE_TTS_CRASH_ONCE_FILE")
    if once_file and not os.path.exists(once_file):
        with open(once_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        _log({"event": "crash_once"})
        os._exit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--hf-repo", default="")
    parser.add_argument("--secondary-hf-repo", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--models-dir", default="/models")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--options-json", default="{}")
    args = parser.parse_args()

    default_sr = 44100 if args.engine == "dia" else 24000
    sample_rate = _env_i("FAKE_TTS_SAMPLE_RATE", default_sr)
    vram_mb = _env_i("FAKE_TTS_VRAM_MB", 8500)
    options = json.loads(args.options_json or "{}")

    _log(
        {
            "event": "start",
            "engine": args.engine,
            "model_key": args.model_key,
            "port": args.port,
            "options": options,
            "hf_home": os.environ.get("HF_HOME"),
        }
    )

    if os.environ.get("FAKE_TTS_EXIT_BEFORE_READY") == "1":
        sys.exit(3)

    ready_logged = {"done": False}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a: object) -> None:
            pass

        def _json(self, status: int, doc: dict) -> None:
            raw = json.dumps(doc).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/ready":
                ready = (time.monotonic() - STARTED) >= _env_f("FAKE_TTS_READY_DELAY", 0.05)
                if ready and not ready_logged["done"]:
                    ready_logged["done"] = True
                    _log({"event": "ready", "engine": args.engine, "model_key": args.model_key})
                self._json(
                    200 if ready else 503,
                    {
                        "ready": ready,
                        "engine": args.engine,
                        "model_key": args.model_key,
                        "sample_rate": sample_rate,
                        "vram_mb": vram_mb,
                    },
                )
            elif self.path == "/health":
                self._json(200, {"status": "ok", "engine": args.engine})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            global _busy
            if self.path not in ("/synthesize", "/synthesize_dialogue"):
                self._json(404, {"error": "not found"})
                return

            req = self._read_json()
            bad_tok = os.environ.get("FAKE_TTS_BAD_REQUEST_TEXT")
            if bad_tok:
                haystack = req.get("text", "") if self.path == "/synthesize" else " ".join(
                    t.get("text", "") for t in req.get("turns", [])
                )
                if bad_tok in haystack:
                    self._json(400, {"error": f"rejected input containing {bad_tok}"})
                    return

            _maybe_crash()

            with _busy_lock:
                _busy += 1
            try:
                if self.path == "/synthesize":
                    _log(
                        {
                            "event": "synth",
                            "engine": args.engine,
                            "model_key": args.model_key,
                            "voice": req.get("voice"),
                            "voice_clip_path": req.get("voice_clip_path"),
                            "voice_clip_transcript": req.get("voice_clip_transcript"),
                            "instructions": req.get("instructions"),
                            "language": req.get("language"),
                            "stream": bool(req.get("stream")),
                            "text_len": len(req.get("text", "")),
                        }
                    )
                    delay = _env_f("FAKE_TTS_SYNTH_DELAY", 0.0)
                    duration_ms = _env_i("FAKE_TTS_AUDIO_MS", 400)
                    if req.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/pcm")
                        self.send_header("X-Sample-Rate", str(sample_rate))
                        self.send_header("X-Sidecar-Vram-Mb", str(vram_mb))
                        self.end_headers()
                        for idx in range(3):
                            if delay > 0:
                                time.sleep(delay / 3.0)
                            chunk = _make_pcm(sample_rate, max(100, duration_ms // 3), 220.0 + idx * 40.0)
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        if delay > 0:
                            time.sleep(delay)
                        pcm = _make_pcm(sample_rate, duration_ms)
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/pcm")
                        self.send_header("Content-Length", str(len(pcm)))
                        self.send_header("X-Sample-Rate", str(sample_rate))
                        self.send_header("X-Sidecar-Vram-Mb", str(vram_mb))
                        self.end_headers()
                        self.wfile.write(pcm)
                else:
                    speakers = req.get("speakers") or []
                    turns = req.get("turns") or []
                    _log(
                        {
                            "event": "dialogue",
                            "engine": args.engine,
                            "model_key": args.model_key,
                            "speakers": [
                                {
                                    "id": s.get("id"),
                                    "voice": s.get("voice"),
                                    "voice_clip_path": s.get("voice_clip_path"),
                                    "voice_clip_transcript": s.get("voice_clip_transcript"),
                                }
                                for s in speakers
                            ],
                            "turns_count": len(turns),
                            "instructions": req.get("instructions"),
                        }
                    )
                    delay = _env_f("FAKE_TTS_SYNTH_DELAY", 0.0)
                    if delay > 0:
                        time.sleep(delay)
                    duration_ms = _env_i("FAKE_TTS_AUDIO_MS", 500) * max(1, len(turns))
                    pcm = _make_pcm(sample_rate, duration_ms, 260.0)
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/pcm")
                    self.send_header("Content-Length", str(len(pcm)))
                    self.send_header("X-Sample-Rate", str(sample_rate))
                    self.send_header("X-Sidecar-Vram-Mb", str(vram_mb))
                    self.end_headers()
                    self.wfile.write(pcm)
            finally:
                with _busy_lock:
                    _busy -= 1
                    if _term_pending and _busy == 0:
                        _log({"event": "term"})
                        os._exit(0)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    def on_term(signum: int, frame: object) -> None:
        global _term_pending
        stubborn = os.environ.get("FAKE_TTS_STUBBORN_SIGTERM") == "1"
        with _busy_lock:
            if stubborn and _busy:
                _term_pending = True
                _log({"event": "term_deferred"})
                return
        _log({"event": "term"})
        os._exit(0)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    server.serve_forever()


if __name__ == "__main__":
    main()
