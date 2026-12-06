"""Qwen3-TTS 1.7B GPU TTS plugin (LS-21).

Supports both:
- Preset speakers + natural-language style/tone ``instructions`` via
  ``Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`` (``Vivian``, ``Ryan``, ``Serena``,
  ``Dylan``, ``Eric``, ``Aiden``, ``Uncle_Fu``, ``Ono_Anna``, ``Sohee``).
- 3-second zero-shot voice cloning via ``Qwen/Qwen3-TTS-12Hz-1.7B-Base`` when
  the caller passes a reference voice clip ID under ``/models/tts-voices/``.

Keeps at most ONE 1.7B checkpoint resident on the GPU at a time, unloading the
other cleanly before swapping so VRAM stays bounded (~5-8 GB on RTX 3090).
"""

from __future__ import annotations

import gc
from typing import Any

from live_stt.tts_plugins.base import (
    PluginBadRequest,
    PluginError,
    TTSSidecarPlugin,
    chunk_sentences,
    crossfade_pcm_int16,
    float_to_int16_pcm,
    resolve_local_model_source,
)

_LANG_MAP: dict[str, str] = {
    "en": "English",
    "english": "English",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "ru": "Russian",
    "russian": "Russian",
    "auto": "Auto",
}


def normalize_qwen_language(language: str | None) -> str:
    if not language:
        return "Auto"
    cleaned = language.strip()
    key = cleaned.lower().replace("_", "-")
    if key in _LANG_MAP:
        return _LANG_MAP[key]
    primary = key.split("-", 1)[0]
    if primary in _LANG_MAP:
        return _LANG_MAP[primary]
    return cleaned


class Qwen3TTSPlugin(TTSSidecarPlugin):
    engine = "qwen3_tts"
    sample_rate = 24000

    def __init__(self) -> None:
        self._model: Any = None
        self._loaded_variant: str | None = None  # "custom_voice" | "base"
        self._model_key: str = "qwen3-tts-1.7b"
        self._custom_repo: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        self._base_repo: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        self._models_dir: str = "/models"
        self._device: str = "cuda"

    def _attn_impl(self) -> str:
        try:
            import flash_attn  # noqa: F401

            return "flash_attention_2"
        except ImportError:
            return "sdpa"

    def _load_variant(self, variant: str) -> None:
        if self._loaded_variant == variant and self._model is not None:
            return
        import torch
        from qwen_tts import Qwen3TTSModel

        if self._model is not None:
            del self._model
            self._model = None
            self._loaded_variant = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if variant == "base":
            src, local_only = resolve_local_model_source(
                self._models_dir, self._model_key, self._base_repo, suffix="-secondary"
            )
        else:
            src, local_only = resolve_local_model_source(
                self._models_dir, self._model_key, self._custom_repo
            )

        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        device_map = "cuda:0" if self._device == "cuda" else "cpu"
        kwargs: dict[str, Any] = {
            "device_map": device_map,
            "dtype": dtype,
            "attn_implementation": self._attn_impl(),
        }
        if local_only:
            kwargs["local_files_only"] = True
        try:
            self._model = Qwen3TTSModel.from_pretrained(src, **kwargs)
        except TypeError:
            # Older qwen-tts builds use torch_dtype instead of dtype
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            self._model = Qwen3TTSModel.from_pretrained(src, **kwargs)
        self._loaded_variant = variant

    def load(
        self,
        *,
        model_key: str,
        hf_repo_id: str,
        secondary_hf_repo_id: str | None,
        models_dir: str,
        device: str,
        options: dict[str, Any],
    ) -> None:
        import torch

        self._model_key = model_key
        self._custom_repo = hf_repo_id
        self._base_repo = secondary_hf_repo_id or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        self._models_dir = models_dir
        self._device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        self._load_variant("custom_voice")

    def _synthesize_segment(
        self,
        text: str,
        *,
        voice: str,
        voice_clip_path: str | None,
        voice_clip_transcript: str | None,
        instructions: str | None,
        language: str | None,
    ) -> bytes:
        lang = normalize_qwen_language(language)
        if voice_clip_path:
            self._load_variant("base")
            kwargs: dict[str, Any] = {
                "text": text,
                "language": lang,
                "ref_audio": voice_clip_path,
            }
            if voice_clip_transcript:
                kwargs["ref_text"] = voice_clip_transcript
            else:
                kwargs["x_vector_only_mode"] = True
            wavs, sr = self._model.generate_voice_clone(**kwargs)
        else:
            self._load_variant("custom_voice")
            kwargs = {
                "text": text,
                "language": lang,
                "speaker": voice or "Ryan",
            }
            if instructions:
                kwargs["instruct"] = instructions
            wavs, sr = self._model.generate_custom_voice(**kwargs)

        if sr:
            self.sample_rate = int(sr)
        if not wavs:
            raise PluginError("Qwen3-TTS returned no audio waveform")
        return float_to_int16_pcm(wavs[0])

    def synthesize_single(
        self,
        *,
        text: str,
        voice: str,
        voice_clip_path: str | None = None,
        voice_clip_transcript: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        if not text or not text.strip():
            raise PluginBadRequest("input text must not be empty")
        chunks = chunk_sentences(text, max_chars=400)
        pcm_parts = [
            self._synthesize_segment(
                c,
                voice=voice,
                voice_clip_path=voice_clip_path,
                voice_clip_transcript=voice_clip_transcript,
                instructions=instructions,
                language=language,
            )
            for c in chunks
        ]
        return crossfade_pcm_int16(pcm_parts, self.sample_rate, fade_ms=20.0)


def create_plugin() -> TTSSidecarPlugin:
    return Qwen3TTSPlugin()
