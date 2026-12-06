"""HTTP API tests for ``POST /v1/audio/speech/dialogue`` and LS-21
single-turn GPU TTS extensions (``instructions``, ``X-Audio-Duration-Ms``,
``Retry-After``, privacy / ``gpu-monitor`` contract).

Drives ``tests/fakes/fake_tts_sidecar.py`` through a real loopback
``serve_admin_http()`` server so JSON parsing, validation, voice clip
resolution, sidecar HTTP transport, audio encoding, headers, stats, and
privacy guarantees are all tested end to end with zero GPU or model weights.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

import pytest

from live_stt import db, gpu, tts, tts_http, tts_sidecar, tts_voices
from live_stt.admin_http import serve_admin_http
from live_stt.admission import WorkerBudget
from live_stt.backends import installer
from live_stt.config import Settings
from live_stt.recent_requests import ALLOWED_FIELDS, RecentRequests
from live_stt.state import ServerState
from live_stt.tts_sessions import TTSSessionTracker

FAKE_SIDECAR = str(Path(__file__).resolve().parent / "fakes" / "fake_tts_sidecar.py")


def _make_wav_bytes(duration_sec: float = 2.0, sample_rate: int = 24000) -> bytes:
    n_frames = int(sample_rate * duration_sec)
    step = 2.0 * math.pi * 220.0 / sample_rate
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = [int(4000 * math.sin(i * step)) for i in range(n_frames)]
        wf.writeframes(struct.pack(f"<{len(frames)}h", *frames))
    return buf.getvalue()


def _setup_fake_gpu_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engines: tuple[str, ...] = ("orpheus", "qwen3_tts", "chatterbox", "dia", "moss_ttsd", "vibevoice"),
    *,
    free_vram_mb: int = 24000,
    total_vram_mb: int = 24576,
) -> tuple[Settings, Path]:
    db_path = tmp_path / "live_stt.db"
    conn = db.connect(str(db_path))
    installer.ensure_schema(conn)
    for eng in engines:
        inst_dir = tmp_path / "backends" / eng / "cuda" / "v1-cu126"
        venv_bin = inst_dir / "venv" / "bin"
        venv_bin.mkdir(parents=True, exist_ok=True)
        py_link = venv_bin / "python"
        if not py_link.exists():
            os.symlink(sys.executable, py_link)
        conn.execute(
            "INSERT OR REPLACE INTO installed_backends VALUES (?,?,?,?,?,?,1)",
            (eng, "cuda", "v1-cu126", "sha", str(inst_dir), "2026-01-01T00:00:00+00:00"),
        )
    conn.commit()
    conn.close()

    log_path = tmp_path / "fake_sidecar.jsonl"
    monkeypatch.setenv("FAKE_TTS_LOG", str(log_path))
    monkeypatch.setenv("FAKE_TTS_READY_DELAY", "0.02")
    monkeypatch.setenv("FAKE_TTS_SYNTH_DELAY", "0.0")
    monkeypatch.setenv("FAKE_TTS_AUDIO_MS", "300")
    monkeypatch.setattr(tts_sidecar, "_sidecar_server_script", lambda: FAKE_SIDECAR)
    monkeypatch.setattr(gpu, "device_name", lambda: "NVIDIA GeForce RTX 3090")
    monkeypatch.setattr(gpu, "total_vram_mb", lambda: total_vram_mb)
    monkeypatch.setattr(gpu, "free_vram_mb", lambda: free_vram_mb)
    monkeypatch.setattr(gpu, "compute_cap", lambda: 8.6)

    settings = Settings(
        _env_file=None,
        db_path=str(db_path),
        backends_dir=str(tmp_path / "backends"),
        models_dir=str(tmp_path / "models"),
        tts_voices_dir=str(tmp_path / "voices"),
        tts_sidecar_idle_timeout_sec=30.0,
        tts_sidecar_ready_timeout_sec=10.0,
        tts_exclusive_job_timeout_sec=15.0,
    )
    return settings, log_path


def _post_raw(url: str, payload: dict) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers.items())


# --- Request validation ---------------------------------------------------


def test_dialogue_validation_rejects_bad_payloads() -> None:
    settings = Settings(_env_file=None, tts_dialogue_max_chars=100)
    tracker = TTSSessionTracker()

    def call(payload: bytes | dict, draining: bool = False) -> tuple[int, bytes, dict]:
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        st, body, _, hdrs = tts_http.handle_dialogue_request(
            content_type="application/json",
            body=raw,
            settings=settings,
            tracker=tracker,
            draining=draining,
        )
        assert isinstance(body, bytes)
        return st, body, hdrs

    # Draining -> 503
    st, body, _ = call({"model": "dia-1.6b"}, draining=True)
    assert st == 503 and b"draining" in body

    # Bad JSON -> 400
    st, _, _ = call(b"{not-json")
    assert st == 400

    # Missing model -> 400
    st, body, _ = call({"speakers": [{"id": "A", "voice": "v"}], "turns": [{"speaker": "A", "text": "hi"}]})
    assert st == 400 and b"model" in body

    # Unknown model -> 400
    st, body, _ = call({"model": "vibevoice-1.5b", "speakers": [], "turns": []})
    assert st == 400 and b"unknown TTS model" in body

    # Single-turn model rejected on dialogue endpoint -> 400
    for single_model in ("kokoro-82m-v1", "orpheus-3b", "qwen3-tts-1.7b", "chatterbox"):
        st, body, _ = call(
            {
                "model": single_model,
                "speakers": [{"id": "A", "voice": "tara"}],
                "turns": [{"speaker": "A", "text": "hi"}],
            }
        )
        assert st == 400 and b"/v1/audio/speech" in body

    # Bad response_format -> 400
    st, body, _ = call(
        {
            "model": "dia-1.6b",
            "response_format": "ogg",
            "speakers": [{"id": "A", "voice": "S1"}],
            "turns": [{"speaker": "A", "text": "hi"}],
        }
    )
    assert st == 400 and b"response_format" in body

    # Missing / empty speakers -> 400
    st, body, _ = call({"model": "dia-1.6b", "speakers": [], "turns": [{"speaker": "A", "text": "hi"}]})
    assert st == 400 and b"speakers" in body

    # Too many speakers for dia-1.6b (max_speakers=2) -> 400
    st, body, _ = call(
        {
            "model": "dia-1.6b",
            "speakers": [
                {"id": "A", "voice": "S1"},
                {"id": "B", "voice": "S2"},
                {"id": "C", "voice": "S3"},
            ],
            "turns": [{"speaker": "A", "text": "hi"}],
        }
    )
    assert st == 400 and b"at most 2 speaker(s)" in body

    # Duplicate speaker IDs -> 400
    st, body, _ = call(
        {
            "model": "moss-ttsd-8b",
            "speakers": [{"id": "A", "voice": "S1"}, {"id": "A", "voice": "S2"}],
            "turns": [{"speaker": "A", "text": "hi"}],
        }
    )
    assert st == 400 and b"duplicate speaker id" in body

    # Undeclared speaker in turn -> 400
    st, body, _ = call(
        {
            "model": "dia-1.6b",
            "speakers": [{"id": "A", "voice": "S1"}],
            "turns": [{"speaker": "B", "text": "who am I?"}],
        }
    )
    assert st == 400 and b"not declared" in body

    # Empty turn text -> 400
    st, body, _ = call(
        {
            "model": "dia-1.6b",
            "speakers": [{"id": "A", "voice": "S1"}],
            "turns": [{"speaker": "A", "text": "   "}],
        }
    )
    assert st == 400 and b"text" in body

    # Exceeds tts_dialogue_max_chars -> 400
    st, body, _ = call(
        {
            "model": "dia-1.6b",
            "speakers": [{"id": "A", "voice": "S1"}],
            "turns": [{"speaker": "A", "text": "x" * 101}],
        }
    )
    assert st == 400 and b"exceeds limit" in body


# --- End-to-end HTTP happy path + headers + voice clip resolution + privacy ---


@pytest.mark.asyncio
async def test_live_http_dialogue_and_tier1_speech_with_fake_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, log_path = _setup_fake_gpu_env(tmp_path, monkeypatch)

    # Save a custom reference voice clip with transcript sidecar
    saved = tts_voices.save_voice_clip(
        settings,
        voice_id="host_alice",
        wav_bytes=_make_wav_bytes(2.0),
        transcript="Welcome back to the podcast.",
        language="en",
    )

    # Stub mp3 encoding so the test passes even in the slim test-unit image (no ffmpeg)
    orig_pcm_to_format = tts.pcm_to_format

    def fake_pcm_to_format(pcm_bytes: bytes, sample_rate: int, response_format: str) -> tuple[bytes, str]:
        if response_format == "mp3":
            return b"ID3\x03\x00\x00\x00\x00\x00\x00" + pcm_bytes[:64], "audio/mpeg"
        return orig_pcm_to_format(pcm_bytes, sample_rate, response_format)

    monkeypatch.setattr(tts, "pcm_to_format", fake_pcm_to_format)

    recent = RecentRequests()
    state = ServerState(
        settings=settings,
        budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots),
        recent_requests=recent,
    )
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        secret_phrase = "TOP_SECRET_PODCAST_SCRIPT_99421"

        # 1. Tier 1 single-turn GPU model (qwen3-tts-1.7b) with instructions + WAV
        st, body, hdrs = _post_raw(
            f"{base_url}/v1/audio/speech",
            {
                "model": "qwen3-tts-1.7b",
                "voice": "host_alice",
                "input": f"Hello {secret_phrase}!",
                "instructions": "Speak warmly and enthusiastically",
                "language": "en",
                "response_format": "wav",
            },
        )
        assert st == 200, body
        assert hdrs.get("Content-Type") == "audio/wav"
        assert body.startswith(b"RIFF")
        assert int(hdrs.get("X-Audio-Duration-Ms", "0")) >= 200

        # 2. Tier 2 dialogue GPU model (moss-ttsd-8b) with MP3 + custom voice clip
        st, body, hdrs = _post_raw(
            f"{base_url}/v1/audio/speech/dialogue",
            {
                "model": "moss-ttsd-8b",
                "speakers": [
                    {"id": "A", "voice": "host_alice"},
                    {"id": "B", "voice": "S2"},
                ],
                "turns": [
                    {"speaker": "A", "text": f"Intro {secret_phrase}"},
                    {"speaker": "B", "text": "Great question!"},
                ],
                "instructions": "Natural podcast pacing",
                "response_format": "mp3",
            },
        )
        assert st == 200, body
        assert hdrs.get("Content-Type") == "audio/mpeg"
        assert body.startswith(b"ID3")
        assert int(hdrs.get("X-Audio-Duration-Ms", "0")) >= 500

        # 3. Tier 2 non-exclusive dialogue model (dia-1.6b) with PCM
        st, body, hdrs = _post_raw(
            f"{base_url}/v1/audio/speech/dialogue",
            {
                "model": "dia-1.6b",
                "speakers": [{"id": "A", "voice": "S1"}, {"id": "B", "voice": "S2"}],
                "turns": [{"speaker": "A", "text": "Hi! (laughs)"}, {"speaker": "B", "text": "Hey!"}],
                "response_format": "pcm",
            },
        )
        assert st == 200, body
        assert hdrs.get("Content-Type") == "audio/pcm"
        assert len(body) > 0 and len(body) % 2 == 0
        assert int(hdrs.get("X-Audio-Duration-Ms", "0")) >= 500

        # Verify the fake sidecar received instructions + resolved voice clip path & transcript
        events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        synth_ev = next(e for e in events if e["event"] == "synth")
        assert synth_ev["instructions"] == "Speak warmly and enthusiastically"
        assert synth_ev["voice_clip_path"] == saved.wav_path
        assert synth_ev["voice_clip_transcript"] == "Welcome back to the podcast."

        dial_ev = next(e for e in events if e["event"] == "dialogue" and e["model_key"] == "moss-ttsd-8b")
        assert dial_ev["instructions"] == "Natural podcast pacing"
        assert dial_ev["speakers"][0]["voice_clip_path"] == saved.wav_path
        assert dial_ev["speakers"][0]["voice_clip_transcript"] == "Welcome back to the podcast."
        assert dial_ev["speakers"][1]["voice_clip_path"] is None

        # Privacy + observability check: secret_phrase must NEVER appear in /api/stats,
        # /api/requests/recent, or /metrics; and /api/requests/recent keeps CONTRACT_KEYS exact.
        with urllib.request.urlopen(f"{base_url}/api/stats", timeout=5) as resp:
            stats_raw = resp.read().decode()
        assert secret_phrase not in stats_raw
        stats_doc = json.loads(stats_raw)
        assert stats_doc["tts"]["completed_total"] == 3
        assert len(stats_doc["tts"]["recent_requests"]) == 3
        modes = {r["mode"] for r in stats_doc["tts"]["recent_requests"]}
        assert modes == {"single", "dialogue"}

        with urllib.request.urlopen(f"{base_url}/api/requests/recent", timeout=5) as resp:
            recent_raw = resp.read().decode()
        assert secret_phrase not in recent_raw
        recent_doc = json.loads(recent_raw)
        assert len(recent_doc["requests"]) == 3
        for entry in recent_doc["requests"]:
            assert set(entry.keys()) == set(ALLOWED_FIELDS)

        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as resp:
            metrics_raw = resp.read().decode()
        assert secret_phrase not in metrics_raw
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_dialogue_error_responses_propagate_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unactivated backend -> 503 WITHOUT Retry-After
    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "empty.db"),
        backends_dir=str(tmp_path / "backends"),
    )
    state = ServerState(
        settings=settings,
        budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots),
    )
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        st, body, hdrs = _post_raw(
            f"http://127.0.0.1:{port}/v1/audio/speech/dialogue",
            {
                "model": "moss-ttsd-8b",
                "speakers": [{"id": "A", "voice": "S1"}],
                "turns": [{"speaker": "A", "text": "Hello"}],
            },
        )
        assert st == 503
        assert "Retry-After" not in hdrs
        assert b"not installed/activated" in body

        # Simulated VRAM busy -> 503 WITH Retry-After
        def raise_busy(*args, **kwargs):
            raise tts_sidecar.TTSSidecarVramBusy("insufficient VRAM", retry_after_sec=17)

        monkeypatch.setattr(tts_sidecar.get_manager(), "synthesize_dialogue", raise_busy)
        st, body, hdrs = _post_raw(
            f"http://127.0.0.1:{port}/v1/audio/speech/dialogue",
            {
                "model": "dia-1.6b",
                "speakers": [{"id": "A", "voice": "S1"}],
                "turns": [{"speaker": "A", "text": "Hello"}],
            },
        )
        assert st == 503
        assert hdrs.get("Retry-After") == "17"
        assert state.tts_sessions.rejected_vram_total == 1
    finally:
        server.shutdown()
