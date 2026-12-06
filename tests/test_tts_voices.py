"""Reference voice clip storage & HTTP CRUD API tests (LS-21).

Tests ``live_stt/tts_voices.py`` directly and ``GET/POST/DELETE /api/tts-voices``
plus discovery reflection in ``GET /api/tts-engines`` and ``GET /v1/models``
against a real loopback ``serve_admin_http()`` server.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import urllib.error
import urllib.request
import wave
from pathlib import Path

import pytest

from live_stt import tts_voices
from live_stt.admin_http import serve_admin_http
from live_stt.admission import WorkerBudget
from live_stt.config import Settings
from live_stt.state import ServerState


def _make_wav_bytes(duration_sec: float = 2.0, sample_rate: int = 24000, channels: int = 1) -> bytes:
    n_frames = int(sample_rate * duration_sec)
    step = 2.0 * math.pi * 220.0 / sample_rate
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = [int(4000 * math.sin(i * step)) for i in range(n_frames * channels)]
        wf.writeframes(struct.pack(f"<{len(frames)}h", *frames))
    return buf.getvalue()


def _multipart(fields: dict[str, bytes | tuple[str, bytes]]) -> tuple[str, bytes]:
    boundary = "----lsttTestBoundary98765"
    parts: list[bytes] = []
    for name, val in fields.items():
        if isinstance(val, tuple):
            filename, data = val
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
                + data
                + b"\r\n"
            )
        else:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
                + val
                + b"\r\n"
            )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def test_validate_voice_id_rejects_traversal_and_bad_chars() -> None:
    assert tts_voices.validate_voice_id("host_a-1") == "host_a-1"
    assert tts_voices.validate_voice_id("HostUpper") == "HostUpper"
    for bad in ("", "../escape", "foo/bar", "a b", ".hidden", "-leading-dash", "x" * 65):
        with pytest.raises(tts_voices.VoiceClipError):
            tts_voices.validate_voice_id(bad)


def test_validate_wav_bytes_checks_format_and_duration() -> None:
    good = _make_wav_bytes(duration_sec=3.0, sample_rate=24000)
    dur, sr, ch = tts_voices._inspect_wav_bytes(good)
    assert sr == 24000 and ch == 1
    assert 2.9 <= dur <= 3.1

    with pytest.raises(tts_voices.VoiceClipError, match="valid PCM WAV"):
        tts_voices._inspect_wav_bytes(b"not a wav file")

    too_short = _make_wav_bytes(duration_sec=0.1)
    with pytest.raises(tts_voices.VoiceClipError, match="too short"):
        tts_voices._inspect_wav_bytes(too_short)

    too_long = _make_wav_bytes(duration_sec=32.0, sample_rate=8000)
    with pytest.raises(tts_voices.VoiceClipError, match="too long"):
        tts_voices._inspect_wav_bytes(too_long)


def test_save_list_resolve_delete_and_sidecar_transcripts(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    settings = Settings(_env_file=None, tts_voices_dir=str(voices_dir), db_path=str(tmp_path / "live_stt.db"))

    saved = tts_voices.save_voice_clip(
        settings,
        voice_id="host_alice",
        wav_bytes=_make_wav_bytes(2.5),
        transcript="Welcome to Learning Podcasts.",
        language="en",
        description="Warm female host",
    )
    assert saved.id == "host_alice"
    assert saved.transcript == "Welcome to Learning Podcasts."
    assert saved.language == "en"
    assert saved.description == "Warm female host"
    assert Path(saved.wav_path).is_file()

    # Also drop a manual .wav + .txt sidecar pair directly into the directory
    (voices_dir / "host_bob.wav").write_bytes(_make_wav_bytes(1.5))
    (voices_dir / "host_bob.txt").write_text("Hey everyone, I am Bob.\n", encoding="utf-8")

    found = {v.id: v for v in tts_voices.list_voices(settings)}
    assert set(found) == {"host_alice", "host_bob"}
    assert found["host_bob"].transcript == "Hey everyone, I am Bob."

    resolved = tts_voices.resolve_voice_clip(settings, "host_alice")
    assert resolved is not None and resolved.transcript == "Welcome to Learning Podcasts."
    assert tts_voices.resolve_voice_clip(settings, "nonexistent") is None
    assert tts_voices.resolve_voice_clip(settings, "../bad") is None

    tts_voices.delete_voice_clip(settings, "host_alice")
    assert tts_voices.resolve_voice_clip(settings, "host_alice") is None
    with pytest.raises(FileNotFoundError):
        tts_voices.delete_voice_clip(settings, "host_alice")


def test_readonly_models_dir_falls_back_to_data_dir(tmp_path: Path) -> None:
    ro_models = tmp_path / "ro_models"
    ro_models.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    os.chmod(ro_models, 0o555)
    try:
        # When running as root inside Docker test container, chmod 0555 may still be writable;
        # point models_dir through a regular file so mkdir fails with NotADirectoryError everywhere.
        blocker = tmp_path / "ro_file"
        blocker.write_text("ro")
        settings = Settings(
            _env_file=None,
            models_dir=str(blocker),
            tts_voices_dir=None,
            db_path=str(data_dir / "live_stt.db"),
        )
        saved = tts_voices.save_voice_clip(
            settings, voice_id="fallback_voice", wav_bytes=_make_wav_bytes(1.5)
        )
        assert saved.source == "data"
        assert str(data_dir / "tts-voices") in saved.wav_path
        assert tts_voices.resolve_voice_clip(settings, "fallback_voice") is not None
    finally:
        os.chmod(ro_models, 0o755)


@pytest.mark.asyncio
async def test_http_tts_voices_crud_and_model_discovery_reflection(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    settings = Settings(
        _env_file=None,
        tts_voices_dir=str(voices_dir),
        tts_deps_dir=str(tmp_path / "tts_deps"),
        db_path=str(tmp_path / "live_stt.db"),
    )
    state = ServerState(
        settings=settings,
        budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots),
    )
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"

        # Initially empty
        with urllib.request.urlopen(f"{base_url}/api/tts-voices", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        assert doc["voices"] == []

        # Upload a valid reference voice clip
        ct, body = _multipart(
            {
                "voice_id": b"podcast_host_a",
                "transcript": b"Hello listeners, welcome to the show.",
                "language": b"en",
                "description": b"Main host",
                "file": ("host_a.wav", _make_wav_bytes(3.0)),
            }
        )
        req = urllib.request.Request(
            f"{base_url}/api/tts-voices", data=body, headers={"Content-Type": ct}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            up = json.loads(resp.read().decode())
        assert up["voice"]["id"] == "podcast_host_a"
        assert up["voice"]["transcript"] == "Hello listeners, welcome to the show."

        # Invalid WAV upload returns 400
        bad_ct, bad_body = _multipart({"voice_id": b"bad_wav", "file": ("bad.wav", b"garbage")})
        req_bad = urllib.request.Request(
            f"{base_url}/api/tts-voices", data=bad_body, headers={"Content-Type": bad_ct}, method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad, timeout=5)
        assert exc_info.value.code == 400

        # Uploaded voice surfaces in GET /api/tts-engines and GET /v1/models for cloning engines
        with urllib.request.urlopen(f"{base_url}/api/tts-engines", timeout=5) as resp:
            ed = json.loads(resp.read().decode())
        by_id = {m["id"]: m for m in ed["models"]}
        assert "podcast_host_a" in by_id["qwen3-tts-1.7b"]["voices"]
        assert "podcast_host_a" in by_id["chatterbox"]["voices"]
        assert "podcast_host_a" in by_id["moss-ttsd-8b"]["voices"]
        assert "podcast_host_a" in by_id["vibevoice-7b"]["voices"]
        assert "podcast_host_a" in by_id["dia-1.6b"]["voices"]
        assert "podcast_host_a" not in by_id["orpheus-3b"]["voices"]
        assert "podcast_host_a" not in by_id["kokoro-82m-v1"]["voices"]

        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as resp:
            md = json.loads(resp.read().decode())
        v1_by_id = {m["id"]: m for m in md["data"]}
        assert "podcast_host_a" in v1_by_id["moss-ttsd-8b"]["voices"]

        # DELETE removes it; second DELETE returns 404
        req_del = urllib.request.Request(f"{base_url}/api/tts-voices/podcast_host_a", method="DELETE")
        with urllib.request.urlopen(req_del, timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode())["deleted"] == "podcast_host_a"

        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(req_del, timeout=5)
        assert exc_404.value.code == 404
    finally:
        server.shutdown()
