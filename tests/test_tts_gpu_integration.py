"""Real-GPU integration tests for the 6 LS-21 RTX-3090 TTS engines.

Marked ``integration``, ``gpu``, and ``model`` so unit CI (``./test.sh --docker``)
never runs them. Intended to run on ``homesrv3`` (RTX 3090 24 GB, ``sm_86``)
after installing/activating desired engines via ``POST /api/backends/install`` +
``POST /api/backends/activate`` and caching weights via
``./scripts/fetch_tts_model.sh``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request

import pytest

from live_stt import gpu, tts_models, tts_sidecar, vram
from live_stt.backends import installer
from live_stt.config import Settings

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.model]


def _require_rtx3090_and_active_engine(engine: str) -> Settings:
    cc = gpu.compute_cap()
    total = gpu.total_vram_mb()
    if cc is None or total is None or cc < 8.0 or total < 20000:
        pytest.skip(f"requires Ampere+ >=20 GB GPU (got cc={cc}, vram={total} MiB)")
    settings = Settings()
    active = installer.get_active_backend(settings.db_path, engine)
    if active is None:
        pytest.skip(f"backend {engine}:cuda not installed/activated in {settings.db_path}")
    return settings


@pytest.mark.parametrize(
    ("model_key", "text", "instructions"),
    [
        ("orpheus-3b", "Welcome back! <laugh> That was genuinely surprising.", None),
        ("qwen3-tts-1.7b", "Today we explore how neural audio codecs work.", "Warm, clear podcast host."),
        ("chatterbox", "Expressive local speech synthesis works without cloud APIs.", None),
    ],
)
def test_tier1_single_turn_real_gpu_synthesis(
    model_key: str, text: str, instructions: str | None
) -> None:
    spec = tts_models.resolve(model_key)
    settings = _require_rtx3090_and_active_engine(spec.engine)
    mgr = tts_sidecar.get_manager()
    t0 = time.monotonic()
    pcm, sr = mgr.synthesize_single(
        settings, spec, text=text, voice=spec.default_voice, instructions=instructions
    )
    elapsed = time.monotonic() - t0
    assert sr == spec.sample_rate
    assert len(pcm) > sr * 2 * 0.5  # at least 0.5 s of 16-bit mono PCM
    audio_sec = len(pcm) / (sr * 2)
    rtf = elapsed / audio_sec
    snap = mgr.snapshot()[spec.engine]
    print(f"[CALIBRATION] {model_key}: vram_mb={snap['vram_mb']} audio_sec={audio_sec:.2f} elapsed={elapsed:.2f}s rtf={rtf:.3f}")


@pytest.mark.parametrize("model_key", ["dia-1.6b", "moss-ttsd-8b", "vibevoice-7b"])
def test_tier2_dialogue_real_gpu_synthesis(model_key: str) -> None:
    spec = tts_models.resolve(model_key)
    settings = _require_rtx3090_and_active_engine(spec.engine)
    mgr = tts_sidecar.get_manager()
    t0 = time.monotonic()
    pcm, sr = mgr.synthesize_dialogue(
        settings,
        spec,
        speakers=[{"id": "A", "voice": spec.default_voice}, {"id": "B", "voice": spec.supported_voices[-1]}],
        turns=[
            {"speaker": "A", "text": "Welcome to Learning Podcasts! Ready to dig into today's topic?"},
            {"speaker": "B", "text": "Absolutely, let's break it down step by step."},
        ],
        instructions="Natural conversational podcast pacing",
    )
    elapsed = time.monotonic() - t0
    assert sr == spec.sample_rate
    assert len(pcm) > sr * 2 * 1.0
    audio_sec = len(pcm) / (sr * 2)
    rtf = elapsed / audio_sec
    snap = mgr.snapshot()[spec.engine]
    print(f"[CALIBRATION] {model_key}: vram_mb={snap['vram_mb']} audio_sec={audio_sec:.2f} elapsed={elapsed:.2f}s rtf={rtf:.3f}")


def test_live_server_smoke_if_url_configured() -> None:
    base_url = os.environ.get("LSTT_GPU_TEST_URL")
    if not base_url:
        pytest.skip("set LSTT_GPU_TEST_URL=http://10.100.0.54:8000 to run live server smoke test")
    with urllib.request.urlopen(f"{base_url}/api/tts-engines", timeout=10) as resp:
        assert resp.status == 200
        doc = json.loads(resp.read().decode())
    assert "models" in doc and len(doc["models"]) >= 8
    assert vram.has_other_gpu_work() is False
