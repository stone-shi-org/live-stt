"""TTS (Text-to-Speech) model registry -- mirrors ``live_stt/models.py`` and
``live_stt/diarization_models.py``.

Provides metadata, capability discovery fields, and LS-20 hardware-gating
requirements for all supported TTS models:

- Legacy lightweight engines (``live_stt/tts.py`` + ``TTSWorkerManager``):
  - ``kokoro-82m-v1`` (Apache-2.0, ~82M, default, CPU or GPU)
  - ``piper-en-us`` (Piper ONNX, CPU-only fallback)
- Tier 1 expressive single-turn GPU engines (``POST /v1/audio/speech``,
  managed via ``live_stt/tts_sidecar.py``):
  - ``orpheus-3b`` (Canopy Labs Llama-3B + SNAC 24 kHz, paralinguistic tags)
  - ``qwen3-tts-1.7b`` (Alibaba Qwen3-TTS 1.7B, presets + instructions + 3s cloning)
  - ``chatterbox`` (Resemble AI MIT, multilingual + 10s zero-shot cloning)
- Tier 2 native multi-speaker dialogue GPU engines
  (``POST /v1/audio/speech/dialogue``, managed via ``live_stt/tts_sidecar.py``):
  - ``dia-1.6b`` (Nari Labs, non-exclusive 2-speaker dialogue + non-verbal tags)
  - ``moss-ttsd-8b`` (OpenMOSS MOSS-TTSD v1.0 8B, exclusive VRAM + live-call preemption)
  - ``vibevoice-7b`` (Microsoft VibeVoice 7B MIT, exclusive VRAM + live-call preemption;
    1.5B intentionally skipped due to BGM hallucination & drift quirks)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TTSModelSpec:
    key: str
    hf_repo_id: str
    engine: str  # "kokoro" | "piper" | "orpheus" | "qwen3_tts" | "chatterbox" | "dia" | "moss_ttsd" | "vibevoice"
    sample_rate: int  # e.g. 24000 for Kokoro/Tier1/MOSS/VibeVoice, 22050 for Piper, 44100 for Dia
    default_voice: str
    supported_voices: tuple[str, ...]
    supports_streaming: bool
    measured_peak_vram_mb: int | None = None
    # LS-21 discovery, routing, and LS-20 hardware-gating metadata:
    mode: str = "single"  # "single" | "dialogue" | "both"
    max_speakers: int = 1
    supports_instructions: bool = False
    supports_tags: tuple[str, ...] = ()
    supports_voice_cloning: bool = False
    exclusive_vram: bool = False
    requires_backend_activation: bool = False
    min_vram_mb: int = 0
    min_compute_cap: float = 0.0
    secondary_hf_repo_id: str | None = None


TTS_MODELS: dict[str, TTSModelSpec] = {
    "kokoro-82m-v1": TTSModelSpec(
        key="kokoro-82m-v1",
        hf_repo_id="hexgrad/Kokoro-82M",
        engine="kokoro",
        sample_rate=24000,
        default_voice="af_heart",
        supported_voices=(
            "af_heart",
            "af_bella",
            "af_nicole",
            "af_aoede",
            "af_kore",
            "af_sarah",
            "am_adam",
            "am_michael",
            "bf_emma",
            "bf_isabella",
            "bm_george",
            "bm_lewis",
        ),
        supports_streaming=True,
        measured_peak_vram_mb=1200,
        mode="single",
        max_speakers=1,
        supports_instructions=False,
        supports_tags=(),
        supports_voice_cloning=False,
        exclusive_vram=False,
        requires_backend_activation=False,
        min_vram_mb=0,
        min_compute_cap=0.0,
    ),
    "piper-en-us": TTSModelSpec(
        key="piper-en-us",
        hf_repo_id="rhasspy/piper-voices",
        engine="piper",
        sample_rate=22050,
        default_voice="en_US-lessac-medium",
        supported_voices=(
            "en_US-lessac-medium",
            "en_US-amy-medium",
            "en_US-danny-low",
            "en_US-ryan-medium",
        ),
        supports_streaming=True,
        measured_peak_vram_mb=0,
        mode="single",
        max_speakers=1,
        supports_instructions=False,
        supports_tags=(),
        supports_voice_cloning=False,
        exclusive_vram=False,
        requires_backend_activation=False,
        min_vram_mb=0,
        min_compute_cap=0.0,
    ),
    # --- Tier 1: Expressive single-turn GPU engines (POST /v1/audio/speech) ---
    "orpheus-3b": TTSModelSpec(
        key="orpheus-3b",
        hf_repo_id="canopylabs/orpheus-3b-0.1-ft",
        secondary_hf_repo_id="hubertsiuzdak/snac_24khz",
        engine="orpheus",
        sample_rate=24000,
        default_voice="tara",
        supported_voices=(
            "tara",
            "leah",
            "jess",
            "leo",
            "dan",
            "mia",
            "zac",
            "zoe",
        ),
        supports_streaming=True,
        # Provisional RTX 3090 BF16 figure (~6.5 GB weights + KV cache + SNAC);
        # recalibrate against real nvidia-smi measurement on homesrv3.
        measured_peak_vram_mb=9500,
        mode="single",
        max_speakers=1,
        supports_instructions=False,
        supports_tags=(
            "<laugh>",
            "<chuckle>",
            "<sigh>",
            "<gasp>",
            "<cough>",
            "<sniffle>",
            "<groan>",
            "<yawn>",
        ),
        supports_voice_cloning=False,
        exclusive_vram=False,
        requires_backend_activation=True,
        min_vram_mb=10000,
        min_compute_cap=8.0,
    ),
    "qwen3-tts-1.7b": TTSModelSpec(
        key="qwen3-tts-1.7b",
        hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        secondary_hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        engine="qwen3_tts",
        sample_rate=24000,
        default_voice="Ryan",
        supported_voices=(
            "Vivian",
            "Ryan",
            "Serena",
            "Dylan",
            "Eric",
            "Aiden",
            "Uncle_Fu",
            "Ono_Anna",
            "Sohee",
        ),
        supports_streaming=True,
        # Provisional RTX 3090 BF16 figure (~5-8 GB); recalibrate on homesrv3.
        measured_peak_vram_mb=7500,
        mode="single",
        max_speakers=1,
        supports_instructions=True,
        supports_tags=(),
        supports_voice_cloning=True,
        exclusive_vram=False,
        requires_backend_activation=True,
        min_vram_mb=8000,
        min_compute_cap=8.0,
    ),
    "chatterbox": TTSModelSpec(
        key="chatterbox",
        hf_repo_id="ResembleAI/chatterbox",
        engine="chatterbox",
        sample_rate=24000,
        default_voice="default",
        supported_voices=("default",),
        supports_streaming=True,
        # Provisional RTX 3090 figure (~4-8 GB); recalibrate on homesrv3.
        measured_peak_vram_mb=6500,
        mode="single",
        max_speakers=1,
        supports_instructions=False,
        supports_tags=(),
        supports_voice_cloning=True,
        exclusive_vram=False,
        requires_backend_activation=True,
        min_vram_mb=8000,
        min_compute_cap=8.0,
    ),
    # --- Tier 2: Native multi-speaker dialogue GPU engines (POST /v1/audio/speech/dialogue) ---
    "dia-1.6b": TTSModelSpec(
        key="dia-1.6b",
        hf_repo_id="nari-labs/Dia-1.6B-0626",
        engine="dia",
        sample_rate=44100,
        default_voice="host_a",
        supported_voices=("host_a", "host_b"),
        supports_streaming=False,
        # Provisional RTX 3090 BF16 figure (~6-8 GB); non-exclusive VRAM.
        measured_peak_vram_mb=7500,
        mode="dialogue",
        max_speakers=2,
        supports_instructions=False,
        supports_tags=(
            "(laughs)",
            "(sighs)",
            "(chuckles)",
            "(coughs)",
            "(clears throat)",
            "(gasps)",
            "(sniffs)",
        ),
        supports_voice_cloning=True,
        exclusive_vram=False,
        requires_backend_activation=True,
        min_vram_mb=8000,
        min_compute_cap=8.0,
    ),
    "moss-ttsd-8b": TTSModelSpec(
        key="moss-ttsd-8b",
        hf_repo_id="OpenMOSS-Team/MOSS-TTSD-v1.0",
        secondary_hf_repo_id="OpenMOSS-Team/MOSS-Audio-Tokenizer",
        engine="moss_ttsd",
        sample_rate=24000,
        default_voice="host_a",
        supported_voices=("host_a", "host_b"),
        supports_streaming=False,
        # Provisional RTX 3090 exclusive-VRAM figure (~22 GB); recalibrate on homesrv3.
        measured_peak_vram_mb=22000,
        mode="dialogue",
        max_speakers=5,
        supports_instructions=True,
        supports_tags=("[laughter]", "[sigh]"),
        supports_voice_cloning=True,
        exclusive_vram=True,
        requires_backend_activation=True,
        min_vram_mb=22000,
        min_compute_cap=8.0,
    ),
    "vibevoice-7b": TTSModelSpec(
        key="vibevoice-7b",
        # Microsoft's original repo was removed/archived while retaining MIT;
        # overrideable via local /models/tts/vibevoice-7b/ or Settings.
        # 1.5B is intentionally omitted (BGM hallucination & drift quirks).
        hf_repo_id="vibevoice/VibeVoice-7B-hf",
        engine="vibevoice",
        sample_rate=24000,
        default_voice="host_a",
        supported_voices=("host_a", "host_b"),
        supports_streaming=False,
        # Provisional RTX 3090 exclusive-VRAM figure (~16-22 GB BF16/Q8); recalibrate on homesrv3.
        measured_peak_vram_mb=20000,
        mode="dialogue",
        max_speakers=4,
        supports_instructions=False,
        supports_tags=(),
        supports_voice_cloning=True,
        exclusive_vram=True,
        requires_backend_activation=True,
        min_vram_mb=20000,
        min_compute_cap=8.0,
    ),
}

DEFAULT_TTS_MODEL_KEY = "kokoro-82m-v1"

# Engines served by the isolated per-engine GPU sidecar (live_stt/tts_sidecar.py)
# rather than the legacy Kokoro/Piper TTSWorkerManager.
GPU_SIDECAR_ENGINES: frozenset[str] = frozenset(
    spec.engine for spec in TTS_MODELS.values() if spec.requires_backend_activation
)


def resolve(model_key: str | None) -> TTSModelSpec:
    key = model_key or DEFAULT_TTS_MODEL_KEY
    try:
        return TTS_MODELS[key]
    except KeyError as exc:
        raise KeyError(
            f"unknown TTS model {key!r}; available: {sorted(TTS_MODELS)}"
        ) from exc


def by_engine(engine: str) -> TTSModelSpec:
    for spec in TTS_MODELS.values():
        if spec.engine == engine:
            return spec
    raise KeyError(
        f"unknown TTS engine {engine!r}; available: {sorted(s.engine for s in TTS_MODELS.values())}"
    )
