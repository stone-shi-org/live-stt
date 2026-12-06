"""Dia 1.6B native 2-speaker dialogue GPU TTS plugin (LS-21: nari-labs/Dia-1.6B-0626).

Uses Hugging Face ``transformers`` (``DiaForConditionalGeneration`` +
``AutoProcessor``, 44.1 kHz). Because Dia caps around ~35 s per pass
(``max_new_tokens=3072``, ~86 tokens/sec) and degrades on consecutive identical
speaker tags, this plugin merges adjacent same-speaker turns, maps caller speaker
IDs to ``[S1]``/``[S2]``, partitions long scripts into ~20-25 s turn-aligned
windows, anchors voices using reference clips (+ transcripts when present), and
crossfades window seams cleanly.
"""

from __future__ import annotations

import wave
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


def format_dia_script(
    speakers: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    *,
    prompt_prefix: str = "",
) -> str:
    """Format normalized turns into a Dia ``[S1]``/``[S2]`` script."""
    if not speakers or len(speakers) > 2:
        raise PluginBadRequest("Dia 1.6B supports 1 or 2 speakers")
    spk_map = {str(s["id"]): f"[S{idx + 1}]" for idx, s in enumerate(speakers)}
    merged = merge_consecutive_turns(turns)
    parts: list[str] = []
    if prompt_prefix.strip():
        parts.append(prompt_prefix.strip())
    for turn in merged:
        tag = spk_map.get(turn["speaker"])
        if tag is None:
            raise PluginBadRequest(f"undeclared speaker {turn['speaker']!r}")
        parts.append(f"{tag} {turn['text']}")
    return " ".join(parts)


def _load_wav_mono_float32(path: str, target_sr: int = 44100) -> Any:
    import numpy as np

    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        with wave.open(path, "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)

    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=-1)
    if sr != target_sr and len(data) > 1:
        new_len = int(round(len(data) * target_sr / float(sr)))
        x_old = np.linspace(0.0, 1.0, len(data), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    return data


class DiaPlugin(TTSSidecarPlugin):
    engine = "dia"
    sample_rate = 44100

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
        from transformers import AutoProcessor, DiaForConditionalGeneration

        self._device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        # Use float16 on CUDA (verified on RTX 3090 with transformers 5.x;
        # Dia-1.6B-0626 produces clean speech in fp16).
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        src, local_only = resolve_local_model_source(models_dir, model_key, hf_repo_id)

        self._processor = AutoProcessor.from_pretrained(src, local_files_only=local_only)
        self._model = DiaForConditionalGeneration.from_pretrained(
            src,
            torch_dtype=dtype,
            local_files_only=local_only,
        ).to(self._device)
        self._model.eval()

    def _build_audio_prompt(self, speakers: list[dict[str, Any]]) -> tuple[Any | None, str]:
        """Stitch available speaker reference clips + transcripts into Dia's
        ``[S1] ... [S2] ...`` audio prompt prefix."""
        import numpy as np

        clips: list[Any] = []
        prefix_parts: list[str] = []
        for idx, spk in enumerate(speakers):
            clip_path = spk.get("voice_clip_path")
            transcript = (spk.get("voice_clip_transcript") or "").strip()
            if clip_path and transcript:
                clips.append(_load_wav_mono_float32(str(clip_path), target_sr=self.sample_rate))
                prefix_parts.append(f"[S{idx + 1}] {transcript}")
        if not clips:
            return None, ""
        # Separate two speaker prompt clips with 150ms silence.
        gap = np.zeros(int(self.sample_rate * 0.15), dtype=np.float32)
        stitched = clips[0] if len(clips) == 1 else np.concatenate([clips[0], gap, clips[1]])
        return stitched, " ".join(prefix_parts)

    def synthesize_dialogue(
        self,
        *,
        speakers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
        instructions: str | None = None,
    ) -> bytes:
        import torch

        if not speakers or len(speakers) > 2:
            raise PluginBadRequest("Dia 1.6B supports 1 or 2 speakers")
        merged = merge_consecutive_turns(turns)
        if not merged:
            raise PluginBadRequest("turns must contain at least one non-empty utterance")

        prompt_audio, prompt_prefix = self._build_audio_prompt(speakers)
        windows = partition_dialogue_turns(merged, max_words=60)
        pcm_windows: list[bytes] = []

        for win_turns in windows:
            script = format_dia_script(speakers, win_turns, prompt_prefix=prompt_prefix)
            proc_kwargs: dict[str, Any] = {"text": [script], "padding": True, "return_tensors": "pt"}
            if prompt_audio is not None:
                proc_kwargs["audio"] = prompt_audio
                proc_kwargs["sampling_rate"] = self.sample_rate

            inputs = self._processor(**proc_kwargs).to(self._device)
            prompt_len = (
                int(inputs["decoder_input_ids"].shape[1]) if "decoder_input_ids" in inputs else None
            )
            with torch.inference_mode():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=3072,
                    guidance_scale=3.0,
                    temperature=1.8,
                    top_p=0.90,
                    top_k=45,
                )

            if prompt_len:
                decoded = self._processor.batch_decode(outputs, audio_prompt_len=prompt_len)
            else:
                # Pass audio_prompt_len=None (not 0) when there is no audio
                # prompt so DiaProcessor strips the BOS token properly before
                # DAC decoding.
                decoded = self._processor.batch_decode(outputs)
            if not decoded:
                raise PluginError("Dia 1.6B returned empty audio output")
            pcm_windows.append(float_to_int16_pcm(decoded[0]))

        return crossfade_pcm_int16(pcm_windows, self.sample_rate, fade_ms=30.0)


def create_plugin() -> TTSSidecarPlugin:
    return DiaPlugin()
