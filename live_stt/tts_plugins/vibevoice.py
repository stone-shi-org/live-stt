"""Microsoft VibeVoice 7B exclusive-VRAM multi-speaker dialogue GPU TTS plugin (LS-21).

Explicitly targets VibeVoice **7B** only (skipping 1.5B due to BGM hallucination
and drift quirks). Chunks long scripts at ~2-4 min chapter length (~450 words)
to avoid context degradation, and supports BF16 / 8-bit quantization on RTX 3090.
"""

from __future__ import annotations

from typing import Any

from live_stt.tts_plugins.base import (
    PluginBadRequest,
    PluginError,
    TTSSidecarPlugin,
    crossfade_pcm_int16,
    float_to_int16_pcm,
    merge_consecutive_turns,
    partition_dialogue_turns,
    resolve_local_model_source,
)


def format_vibevoice_script(
    speakers: list[dict[str, Any]],
    turns: list[dict[str, Any]],
) -> str:
    """Format multi-speaker turns as ``Speaker 1: ...\\nSpeaker 2: ...`` for VibeVoice 7B."""
    if not speakers or len(speakers) > 4:
        raise PluginBadRequest("VibeVoice 7B supports 1 to 4 speakers")
    spk_map = {str(s["id"]): f"Speaker {idx + 1}" for idx, s in enumerate(speakers)}
    merged = merge_consecutive_turns(turns)
    lines: list[str] = []
    for turn in merged:
        label = spk_map.get(turn["speaker"])
        if label is None:
            raise PluginBadRequest(f"undeclared speaker {turn['speaker']!r}")
        lines.append(f"{label}: {turn['text']}")
    return "\n".join(lines)


class VibeVoicePlugin(TTSSidecarPlugin):
    engine = "vibevoice"
    sample_rate = 24000

    def __init__(self) -> None:
        self._processor: Any = None
        self._model: Any = None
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
        repo_override = str(options.get("repo_override") or "").strip()
        repo = repo_override or hf_repo_id
        if "1.5b" in repo.lower():
            raise PluginError(
                "VibeVoice 1.5B is explicitly disallowed (BGM hallucination & drift); use VibeVoice 7B"
            )

        import torch
        from transformers import AutoProcessor

        self._device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        quant = str(options.get("quantization", "bf16")).strip().lower()
        src, local_only = resolve_local_model_source(models_dir, model_key, repo)

        self._processor = AutoProcessor.from_pretrained(
            src,
            trust_remote_code=True,
            local_files_only=local_only,
        )
        fe_sr = getattr(getattr(self._processor, "feature_extractor", None), "sampling_rate", None)
        if fe_sr:
            self.sample_rate = int(fe_sr)

        # Do NOT force attn_implementation="sdpa": VibeVoiceAcousticTokenizerModel
        # does not support SDPA yet in transformers 5.x and raises ValueError.
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": local_only,
        }
        if self._device == "cuda":
            load_kwargs["device_map"] = "auto"
            if quant == "8bit":
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                load_kwargs["torch_dtype"] = torch.float16
            else:
                load_kwargs["torch_dtype"] = torch.bfloat16
        else:
            load_kwargs["torch_dtype"] = torch.float32

        # Prefer transformers' AutoModelForTextToWaveform / VibeVoiceForConditionalGeneration
        # with clean fallback to AutoModel for trust_remote_code mirrors.
        model_cls: Any = None
        try:
            from transformers import AutoModelForTextToWaveform

            model_cls = AutoModelForTextToWaveform
        except ImportError:
            from transformers import AutoModel

            model_cls = AutoModel

        self._model = model_cls.from_pretrained(src, **load_kwargs)
        self._model.eval()

    def _build_conversation(
        self,
        speakers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        spk_role = {str(s["id"]): str(idx) for idx, s in enumerate(speakers)}
        spk_clip = {str(s["id"]): s.get("voice_clip_path") for s in speakers}
        seen: set[str] = set()
        conversation: list[dict[str, Any]] = []
        for turn in turns:
            spk_id = str(turn["speaker"])
            role = spk_role.get(spk_id)
            if role is None:
                raise PluginBadRequest(f"undeclared speaker {spk_id!r}")
            content: list[dict[str, Any]] = [{"type": "text", "text": str(turn["text"])}]
            clip = spk_clip.get(spk_id)
            if clip and spk_id not in seen:
                content.append({"type": "audio", "path": str(clip)})
            seen.add(spk_id)
            conversation.append({"role": role, "content": content})
        return conversation

    def synthesize_dialogue(
        self,
        *,
        speakers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
        instructions: str | None = None,
    ) -> bytes:
        import torch

        if not speakers or len(speakers) > 4:
            raise PluginBadRequest("VibeVoice 7B supports 1 to 4 speakers")
        merged = merge_consecutive_turns(turns)
        if not merged:
            raise PluginBadRequest("turns must contain at least one non-empty utterance")

        # Chunk at ~2-4 min chapter length (~450 words) to avoid context drift.
        windows = partition_dialogue_turns(merged, max_words=450)
        pcm_parts: list[bytes] = []

        for win_turns in windows:
            conversation = self._build_conversation(speakers, win_turns)
            inputs = self._processor.apply_chat_template(
                conversation,
                return_dict=True,
                tokenize=True,
                add_generation_prompt=True,
            )
            if hasattr(inputs, "to"):
                try:
                    inputs = inputs.to(self._model.device, self._model.dtype)
                except TypeError:
                    inputs = inputs.to(self._model.device)
            elif isinstance(inputs, dict):
                inputs = {
                    k: v.to(self._model.device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }

            with torch.inference_mode():
                outputs = self._model.generate(**inputs)

            waveform = getattr(outputs, "speech_outputs", None)
            if waveform is None:
                waveform = outputs
            if isinstance(waveform, (list, tuple)) and waveform:
                waveform = waveform[0]
            if waveform is None:
                raise PluginError("VibeVoice 7B returned no audio waveform")
            pcm_parts.append(float_to_int16_pcm(waveform))

        return crossfade_pcm_int16(pcm_parts, self.sample_rate, fade_ms=30.0)


def create_plugin() -> TTSSidecarPlugin:
    return VibeVoicePlugin()
