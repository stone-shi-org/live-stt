"""MOSS-TTSD v1.0 (8B) exclusive-VRAM multi-speaker dialogue GPU TTS plugin (LS-21).

Wraps ``OpenMOSS-Team/MOSS-TTSD-v1.0`` + ``OpenMOSS-Team/MOSS-Audio-Tokenizer``
(24 kHz, 1-5 speakers via ``[S1]``..``[S5]`` tags). Supports BF16 as well as
``bitsandbytes`` 8-bit/4-bit quantization (configured via
``Settings.tts_moss_quantization``) to fit cleanly within a 24 GB RTX 3090 with
chapter-length KV cache headroom.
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


def format_moss_script(
    speakers: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    *,
    instructions: str | None = None,
) -> str:
    """Format multi-speaker turns with ``[S1]``..``[S5]`` tags for MOSS-TTSD v1.0."""
    if not speakers or len(speakers) > 5:
        raise PluginBadRequest("MOSS-TTSD v1.0 supports 1 to 5 speakers")
    spk_map = {str(s["id"]): f"[S{idx + 1}]" for idx, s in enumerate(speakers)}
    merged = merge_consecutive_turns(turns)
    lines: list[str] = []
    for turn in merged:
        tag = spk_map.get(turn["speaker"])
        if tag is None:
            raise PluginBadRequest(f"undeclared speaker {turn['speaker']!r}")
        lines.append(f"{tag} {turn['text']}")
    body = "\n".join(lines)
    if instructions and instructions.strip():
        return f"<|style|>{instructions.strip()}<|/style|>\n{body}"
    return body


class MossTTSDPlugin(TTSSidecarPlugin):
    engine = "moss_ttsd"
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
        import torch
        from transformers import AutoModel, AutoProcessor

        self._device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        quant = str(options.get("quantization", "bf16")).strip().lower()
        src, local_only = resolve_local_model_source(models_dir, model_key, hf_repo_id)

        self._processor = AutoProcessor.from_pretrained(
            src,
            trust_remote_code=True,
            local_files_only=local_only,
        )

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
            elif quant == "4bit":
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
            else:
                load_kwargs["torch_dtype"] = torch.bfloat16
        else:
            load_kwargs["torch_dtype"] = torch.float32

        self._model = AutoModel.from_pretrained(src, **load_kwargs)
        self._model.eval()

    def synthesize_dialogue(
        self,
        *,
        speakers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
        instructions: str | None = None,
    ) -> bytes:
        import torch

        if not speakers or len(speakers) > 5:
            raise PluginBadRequest("MOSS-TTSD v1.0 supports 1 to 5 speakers")
        merged = merge_consecutive_turns(turns)
        if not merged:
            raise PluginBadRequest("turns must contain at least one non-empty utterance")

        # Chapter-length safety partition (~500 words ~= 3 min) to bound KV cache on 24 GB.
        windows = partition_dialogue_turns(merged, max_words=500)
        ref_clips = [spk.get("voice_clip_path") for spk in speakers if spk.get("voice_clip_path")]
        pcm_parts: list[bytes] = []

        for win_turns in windows:
            script = format_moss_script(speakers, win_turns, instructions=instructions)
            proc_kwargs: dict[str, Any] = {"text": script, "return_tensors": "pt"}
            if ref_clips:
                proc_kwargs["prompt_audio"] = ref_clips
            try:
                inputs = self._processor(**proc_kwargs)
            except TypeError:
                proc_kwargs.pop("prompt_audio", None)
                inputs = self._processor(**proc_kwargs)

            if hasattr(inputs, "to"):
                inputs = inputs.to(self._model.device)
            elif isinstance(inputs, dict):
                inputs = {
                    k: v.to(self._model.device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }

            with torch.inference_mode():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=4096,
                    temperature=1.1,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.1,
                    do_sample=True,
                )

            if hasattr(self._processor, "decode_audio"):
                waveform = self._processor.decode_audio(outputs)
            elif hasattr(self._processor, "batch_decode"):
                decoded = self._processor.batch_decode(outputs)
                waveform = decoded[0] if isinstance(decoded, list) and decoded else decoded
            elif hasattr(self._model, "decode_tokens_to_audio"):
                waveform = self._model.decode_tokens_to_audio(outputs)
            else:
                raise PluginError("MOSS-TTSD processor/model exposes no audio decode method")

            pcm_parts.append(float_to_int16_pcm(waveform))

        return crossfade_pcm_int16(pcm_parts, self.sample_rate, fade_ms=30.0)


def create_plugin() -> TTSSidecarPlugin:
    return MossTTSDPlugin()
