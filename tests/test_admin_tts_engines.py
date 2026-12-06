"""GET /api/tts-engines + POST /api/tts-engines/install, against a real
socket and a real serve_admin_http() server -- same pattern
tests/test_admin_diarization_engines.py already uses for the diarization
analogue. tts_installer.install is monkeypatched so this exercises the
HTTP wiring/status-code contract, not a real pip install.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from live_stt import gpu, tts_installer
from live_stt.admin_http import serve_admin_http
from live_stt.admission import WorkerBudget
from live_stt.backends import installer as backend_installer
from live_stt.config import Settings
from live_stt.settings_store import SettingsStore
from live_stt.state import ServerState


def _state(
    settings: Settings | None = None,
    settings_store: SettingsStore | None = None,
) -> ServerState:
    settings = settings or Settings(_env_file=None)
    return ServerState(
        settings=settings,
        budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots),
        settings_store=settings_store,
    )


def _post(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


@pytest.mark.asyncio
async def test_get_tts_engines_lists_every_known_engine(tmp_path) -> None:
    settings = Settings(_env_file=None, tts_deps_dir=str(tmp_path))
    server = serve_admin_http("127.0.0.1", 0, _state(settings))
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tts-engines", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
            assert set(doc["engines"]) == {
                "kokoro",
                "piper",
                "orpheus",
                "qwen3_tts",
                "chatterbox",
                "dia",
                "moss_ttsd",
                "vibevoice",
            }
            assert doc["engines"]["kokoro"]["installed"] is False
            # LS-21 / IN-96 unified model discovery schema
            models_by_id = {m["id"]: m for m in doc["models"]}
            assert set(models_by_id) == {
                "kokoro-82m-v1",
                "piper-en-us",
                "orpheus-3b",
                "qwen3-tts-1.7b",
                "chatterbox",
                "dia-1.6b",
                "moss-ttsd-8b",
                "vibevoice-7b",
            }
            for required_key in (
                "id",
                "installed",
                "active",
                "activatable",
                "unsupported_reason",
                "mode",
                "max_speakers",
                "voices",
                "supports_instructions",
                "supports_tags",
                "vram_mb",
                "exclusive_vram",
            ):
                assert required_key in models_by_id["moss-ttsd-8b"]
            assert models_by_id["moss-ttsd-8b"]["mode"] == "dialogue"
            assert models_by_id["moss-ttsd-8b"]["exclusive_vram"] is True
            assert models_by_id["dia-1.6b"]["mode"] == "dialogue"
            assert models_by_id["dia-1.6b"]["exclusive_vram"] is False
            assert models_by_id["qwen3-tts-1.7b"]["supports_instructions"] is True
            assert "<laugh>" in models_by_id["orpheus-3b"]["supports_tags"]
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_post_install_missing_engine_field_is_400(tmp_path) -> None:
    settings = Settings(_env_file=None, tts_deps_dir=str(tmp_path))
    server = serve_admin_http("127.0.0.1", 0, _state(settings))
    try:
        port = server.server_address[1]
        status, doc = _post(f"http://127.0.0.1:{port}/api/tts-engines/install", {})
        assert status == 400
        assert "engine" in doc["error"]
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_post_install_unknown_engine_is_400(tmp_path) -> None:
    settings = Settings(_env_file=None, tts_deps_dir=str(tmp_path))
    server = serve_admin_http("127.0.0.1", 0, _state(settings))
    try:
        port = server.server_address[1]
        status, doc = _post(f"http://127.0.0.1:{port}/api/tts-engines/install", {"engine": "not_a_real_engine"})
        assert status == 400  # caller's fault, not an upstream failure
        assert "unknown TTS engine" in doc["error"]
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_post_install_success_is_200_and_reflects_in_subsequent_get(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_install(deps_root, engine):
        return tts_installer.TTSInstallResult(engine, f"{deps_root}/{engine}", False)

    monkeypatch.setattr(tts_installer, "install", fake_install)
    settings = Settings(_env_file=None, tts_deps_dir=str(tmp_path))
    server = serve_admin_http("127.0.0.1", 0, _state(settings))
    try:
        port = server.server_address[1]
        status, doc = _post(f"http://127.0.0.1:{port}/api/tts-engines/install", {"engine": "kokoro"})
        assert status == 200
        assert doc["engine"] == "kokoro"
        assert doc["already_installed"] is False
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_post_install_and_activate_gpu_tts_engine_respects_hardware_gate(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_install(conn, install_root, engine, flavor):
        backend_installer.ensure_schema(conn)
        conn.execute(
            "INSERT OR REPLACE INTO installed_backends VALUES (?,?,?,?,?,?,0)",
            (engine, flavor, "v1-cu126", "sha", str(tmp_path / engine), "now"),
        )
        conn.commit()
        return backend_installer.InstalledBackend(
            engine, flavor, "v1-cu126", "sha", str(tmp_path / engine), "now", False
        )

    monkeypatch.setattr(backend_installer, "install", fake_install)
    store = SettingsStore(":memory:")
    settings = Settings(
        _env_file=None,
        tts_deps_dir=str(tmp_path / "tts_deps"),
        backends_dir=str(tmp_path / "backends"),
        db_path=str(tmp_path / "live_stt.db"),
    )
    store.migrate_if_empty(settings)
    server = serve_admin_http("127.0.0.1", 0, _state(settings, settings_store=store))
    try:
        port = server.server_address[1]
        status, doc = _post(f"http://127.0.0.1:{port}/api/tts-engines/install", {"engine": "orpheus"})
        assert status == 200
        assert doc["engine"] == "orpheus"
        assert doc["flavor"] == "cuda"

        # Quadro P1000 (homesrv: 4 GB, sm_61) must be refused with HTTP 422.
        monkeypatch.setattr(gpu, "device_name", lambda: "Quadro P1000")
        monkeypatch.setattr(gpu, "total_vram_mb", lambda: 4096)
        monkeypatch.setattr(gpu, "compute_cap", lambda: 6.1)
        status, doc = _post(f"http://127.0.0.1:{port}/api/tts-engines/activate", {"engine": "orpheus"})
        assert status == 422
        assert doc["reason"] == "gpu_unsupported"
        assert "Quadro P1000" in doc["error"]
        assert "kokoro-82m-v1" in (doc["suggestion"] or "")

        # RTX 3090 (homesrv3: 24 GB, sm_86) succeeds with HTTP 200.
        monkeypatch.setattr(gpu, "device_name", lambda: "NVIDIA GeForce RTX 3090")
        monkeypatch.setattr(gpu, "total_vram_mb", lambda: 24576)
        monkeypatch.setattr(gpu, "compute_cap", lambda: 8.6)
        status, doc = _post(f"http://127.0.0.1:{port}/api/tts-engines/activate", {"engine": "orpheus"})
        assert status == 200
        assert doc["activated"]["engine"] == "orpheus"
        assert doc["activated"]["flavor"] == "cuda"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tts-engines", timeout=5) as resp:
            ed = json.loads(resp.read().decode())
        assert ed["engines"]["orpheus"]["installed"] is True
        assert ed["engines"]["orpheus"]["active"] is True
        assert ed["engines"]["orpheus"]["activatable"] is True
    finally:
        server.shutdown()
