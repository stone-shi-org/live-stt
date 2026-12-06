from __future__ import annotations

import pytest

from live_stt.tts_models import (
    DEFAULT_TTS_MODEL_KEY,
    GPU_SIDECAR_ENGINES,
    TTS_MODELS,
    TTSModelSpec,
    by_engine,
    resolve,
)


def test_default_key_is_registered() -> None:
    assert DEFAULT_TTS_MODEL_KEY in TTS_MODELS


def test_default_entry_is_kokoro() -> None:
    spec = TTS_MODELS[DEFAULT_TTS_MODEL_KEY]
    assert spec.hf_repo_id == "hexgrad/Kokoro-82M"
    assert spec.engine == "kokoro"
    assert spec.sample_rate == 24000
    assert spec.default_voice == "af_heart"
    assert spec.supports_streaming is True
    assert spec.measured_peak_vram_mb == 1200


def test_piper_entry_is_registered() -> None:
    spec = resolve("piper-en-us")
    assert spec.engine == "piper"
    assert spec.sample_rate == 22050
    assert spec.default_voice == "en_US-lessac-medium"
    assert spec.supports_streaming is True
    assert spec.measured_peak_vram_mb == 0


def test_resolve_none_returns_default() -> None:
    assert resolve(None).key == DEFAULT_TTS_MODEL_KEY


def test_resolve_unknown_key_raises_key_error() -> None:
    with pytest.raises(KeyError, match="unknown TTS model"):
        resolve("non-existent-tts-model")


def test_spec_is_frozen() -> None:
    spec = resolve(None)
    with pytest.raises(AttributeError):
        spec.sample_rate = 16000  # type: ignore[misc]


def test_spec_dataclass_shape() -> None:
    assert set(TTSModelSpec.__dataclass_fields__) == {
        "key",
        "hf_repo_id",
        "engine",
        "sample_rate",
        "default_voice",
        "supported_voices",
        "supports_streaming",
        "measured_peak_vram_mb",
        "mode",
        "max_speakers",
        "supports_instructions",
        "supports_tags",
        "supports_voice_cloning",
        "exclusive_vram",
        "requires_backend_activation",
        "min_vram_mb",
        "min_compute_cap",
        "secondary_hf_repo_id",
    }


def test_all_six_gpu_tts_engines_are_registered_with_expected_tiers() -> None:
    assert set(TTS_MODELS) == {
        "kokoro-82m-v1",
        "piper-en-us",
        "orpheus-3b",
        "qwen3-tts-1.7b",
        "chatterbox",
        "dia-1.6b",
        "moss-ttsd-8b",
        "vibevoice-7b",
    }
    # Explicitly skipped per LS-21 spec: VibeVoice 1.5B must NOT be registered.
    assert not any("1.5b" in k.lower() for k in TTS_MODELS)
    assert GPU_SIDECAR_ENGINES == frozenset(
        {"orpheus", "qwen3_tts", "chatterbox", "dia", "moss_ttsd", "vibevoice"}
    )

    # Tier 1: expressive single-turn GPU engines
    orpheus = resolve("orpheus-3b")
    assert orpheus.mode == "single" and orpheus.max_speakers == 1
    assert orpheus.exclusive_vram is False
    assert "<laugh>" in orpheus.supports_tags
    assert orpheus.requires_backend_activation is True
    assert orpheus.min_vram_mb >= 10000 and orpheus.min_compute_cap >= 8.0

    qwen = resolve("qwen3-tts-1.7b")
    assert qwen.mode == "single" and qwen.supports_instructions is True
    assert qwen.supports_voice_cloning is True and qwen.exclusive_vram is False
    assert "Vivian" in qwen.supported_voices and "Ryan" in qwen.supported_voices

    chatterbox = resolve("chatterbox")
    assert chatterbox.mode == "single" and chatterbox.supports_voice_cloning is True
    assert chatterbox.exclusive_vram is False

    # Tier 2: native multi-speaker dialogue engines
    dia = resolve("dia-1.6b")
    assert dia.mode == "dialogue" and dia.max_speakers == 2
    assert dia.exclusive_vram is False
    assert "(laughs)" in dia.supports_tags
    assert dia.sample_rate == 44100

    moss = resolve("moss-ttsd-8b")
    assert moss.mode == "dialogue" and moss.max_speakers >= 2
    assert moss.exclusive_vram is True
    assert moss.min_vram_mb >= 20000 and moss.min_compute_cap >= 8.0

    vibe = resolve("vibevoice-7b")
    assert vibe.mode == "dialogue" and vibe.max_speakers >= 2
    assert vibe.exclusive_vram is True
    assert vibe.min_vram_mb >= 20000 and vibe.min_compute_cap >= 8.0

    for eng in GPU_SIDECAR_ENGINES:
        assert by_engine(eng).engine == eng
    with pytest.raises(KeyError):
        by_engine("unknown_engine")
