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


def _load_wav_mono_tensor(path: str, target_sr: int) -> Any:
    import soundfile as sf
    import torch
    import torchaudio

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(audio).transpose(0, 1).contiguous()
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if int(sr) != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=int(sr), new_freq=target_sr)
    return wav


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
        if self._device == "cuda":
            # OpenMOSS upstream workaround: cuDNN SDPA breaks MossTTSDelay;
            # keep flash / mem-efficient / math SDPA backends enabled.
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)

        quant = str(options.get("quantization", "bf16")).strip().lower()
        src, local_only = resolve_local_model_source(models_dir, model_key, hf_repo_id)

        # MossTTSDelayProcessor.from_pretrained() forwards extra kwargs straight
        # into ProcessorMixin.__init__(), which raises TypeError on
        # `local_files_only`. Pass only `trust_remote_code` (and `codec_path`
        # when the secondary audio tokenizer is pre-staged locally).
        proc_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if secondary_hf_repo_id:
            codec_src, codec_local = resolve_local_model_source(
                models_dir, model_key, secondary_hf_repo_id, suffix="-secondary"
            )
            if codec_local:
                proc_kwargs["codec_path"] = codec_src

        try:
            self._processor = AutoProcessor.from_pretrained(src, **proc_kwargs)
        except TypeError as exc:
            if "Unexpected keyword argument" not in str(exc):
                raise
            # transformers 5.x's AutoProcessor.from_pretrained injects kwargs
            # such as `revision="main"`, which MossTTSDelayProcessor forwards
            # verbatim into ProcessorMixin.__init__(). Load the remote
            # processor class directly to bypass AutoProcessor's kwarg injection.
            from transformers import AutoConfig
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
            auto_map = getattr(cfg, "auto_map", None) or {}
            proc_ref = auto_map.get("AutoProcessor") or "processing_moss_tts.MossTTSDelayProcessor"
            proc_cls = get_class_from_dynamic_module(proc_ref, src)
            self._processor = proc_cls.from_pretrained(src, **proc_kwargs)
        if getattr(self._processor, "audio_tokenizer", None) is not None:
            self._processor.audio_tokenizer = self._processor.audio_tokenizer.to(self._device)
        cfg_sr = getattr(getattr(self._processor, "model_config", None), "sampling_rate", None)
        if cfg_sr:
            self.sample_rate = int(cfg_sr)

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": local_only,
            "attn_implementation": "sdpa" if self._device == "cuda" else "eager",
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

    def _build_conversation(
        self,
        speakers: list[dict[str, Any]],
        script: str,
        *,
        instructions: str | None,
    ) -> tuple[list[list[dict[str, Any]]], str]:
        import torch

        inst = instructions.strip() if instructions and instructions.strip() else None
        per_spk_wavs: list[Any | None] = []
        prompt_text_parts: list[str] = []
        valid_wavs: list[Any] = []
        all_have_clips_and_transcripts = True

        for idx, spk in enumerate(speakers):
            clip_path = spk.get("voice_clip_path")
            transcript = (spk.get("voice_clip_transcript") or "").strip()
            if clip_path:
                wav = _load_wav_mono_tensor(str(clip_path), self.sample_rate)
                per_spk_wavs.append(wav)
                valid_wavs.append(wav)
                if transcript:
                    prompt_text_parts.append(f"[S{idx + 1}] {transcript}")
                else:
                    all_have_clips_and_transcripts = False
            else:
                per_spk_wavs.append(None)
                all_have_clips_and_transcripts = False

        if not valid_wavs:
            msg = self._processor.build_user_message(text=script, instruction=inst)
            return [[msg]], "generation"

        encoded_valid = self._processor.encode_audios_from_wav(
            valid_wavs, sampling_rate=self.sample_rate
        )
        ref_iter = iter(encoded_valid)
        per_spk_refs = [next(ref_iter) if w is not None else None for w in per_spk_wavs]

        if all_have_clips_and_transcripts and prompt_text_parts:
            concat_wav = torch.cat(valid_wavs, dim=-1)
            prompt_codes = self._processor.encode_audios_from_wav(
                [concat_wav], sampling_rate=self.sample_rate
            )[0]
            full_text = f"{' '.join(prompt_text_parts)} {script}"
            return (
                [
                    [
                        self._processor.build_user_message(
                            text=full_text,
                            reference=per_spk_refs,
                            instruction=inst,
                        ),
                        self._processor.build_assistant_message(
                            audio_codes_list=[prompt_codes]
                        ),
                    ]
                ],
                "continuation",
            )

        msg = self._processor.build_user_message(
            text=script,
            reference=per_spk_refs,
            instruction=inst,
        )
        return [[msg]], "generation"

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
        pcm_parts: list[bytes] = []

        for win_turns in windows:
            script = format_moss_script(speakers, win_turns)
            conversations, mode = self._build_conversation(
                speakers, script, instructions=instructions
            )
            batch = self._processor(conversations, mode=mode)
            input_ids = batch["input_ids"].to(self._model.device)
            attention_mask = batch["attention_mask"].to(self._model.device)

            with torch.inference_mode():
                outputs = self._model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=2000,
                    audio_temperature=1.1,
                    audio_top_p=0.9,
                    audio_top_k=50,
                    audio_repetition_penalty=1.1,
                )

            messages = self._processor.decode(outputs)
            wavs = [
                audio
                for msg in (messages or [])
                if msg is not None and getattr(msg, "audio_codes_list", None)
                for audio in msg.audio_codes_list
            ]
            if not wavs:
                raise PluginError("MOSS-TTSD returned no audio waveform")
            waveform = wavs[0] if len(wavs) == 1 else torch.cat(wavs, dim=-1)
            pcm_parts.append(float_to_int16_pcm(waveform))

        return crossfade_pcm_int16(pcm_parts, self.sample_rate, fade_ms=30.0)


def create_plugin() -> TTSSidecarPlugin:
    return MossTTSDPlugin()
