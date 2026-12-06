"""Chatterbox GPU TTS plugin (LS-21: Resemble AI MIT, ~23 languages + 10s cloning)."""

from __future__ import annotations

from typing import Any

from live_stt.tts_plugins.base import (
    PluginBadRequest,
    TTSSidecarPlugin,
    chunk_sentences,
    crossfade_pcm_int16,
    float_to_int16_pcm,
    resolve_local_model_source,
)


class ChatterboxPlugin(TTSSidecarPlugin):
    engine = "chatterbox"
    sample_rate = 24000

    def __init__(self) -> None:
        self._model: Any = None
        self._is_multilingual: bool = False
        self._device: str = "cuda"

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

        self._device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        local_src, is_local = resolve_local_model_source(models_dir, model_key, hf_repo_id)

        # resemble-perth imports `pkg_resources` inside `perth.perth_net`, which
        # was removed in setuptools>=82 and silently sets
        # `perth.PerthImplicitWatermarker = None`, causing Chatterbox's __init__
        # to crash with `TypeError: 'NoneType' object is not callable`. Fall
        # back to DummyWatermarker when that occurs so existing venvs still work.
        try:
            import perth  # type: ignore[import-not-found]

            if getattr(perth, "PerthImplicitWatermarker", None) is None and hasattr(
                perth, "DummyWatermarker"
            ):
                perth.PerthImplicitWatermarker = perth.DummyWatermarker
        except ImportError:
            pass

        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            if is_local and hasattr(ChatterboxMultilingualTTS, "from_local"):
                self._model = ChatterboxMultilingualTTS.from_local(local_src, device=self._device)
            else:
                self._model = ChatterboxMultilingualTTS.from_pretrained(device=self._device)
            self._is_multilingual = True
        except ImportError:
            from chatterbox.tts import ChatterboxTTS

            if is_local and hasattr(ChatterboxTTS, "from_local"):
                self._model = ChatterboxTTS.from_local(local_src, device=self._device)
            else:
                self._model = ChatterboxTTS.from_pretrained(device=self._device)
            self._is_multilingual = False

        if getattr(self._model, "sr", None):
            self.sample_rate = int(self._model.sr)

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
        chunks = chunk_sentences(text, max_chars=360)
        pcm_parts: list[bytes] = []
        lang_id = (language or "en").strip().lower().split("-")[0]
        for chunk in chunks:
            kwargs: dict[str, Any] = {}
            if self._is_multilingual:
                kwargs["language_id"] = lang_id
            if voice_clip_path:
                kwargs["audio_prompt_path"] = voice_clip_path
            wav = self._model.generate(chunk, **kwargs)
            pcm_parts.append(float_to_int16_pcm(wav))
        return crossfade_pcm_int16(pcm_parts, self.sample_rate, fade_ms=20.0)


def create_plugin() -> TTSSidecarPlugin:
    return ChatterboxPlugin()
