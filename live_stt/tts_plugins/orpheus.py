"""Orpheus 3B GPU TTS plugin (LS-21: canopylabs/orpheus-3b-0.1-ft + SNAC 24 kHz).

Runs direct Hugging Face ``transformers`` (BF16 + SDPA) + ``snac`` instead of
vLLM so VRAM stays strictly bounded (~7-10 GB on RTX 3090) and exits cleanly
when unloaded or preempted.
"""

from __future__ import annotations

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

# Canopy Labs Orpheus Llama-3B special speech token constants:
SOH_TOKEN_ID = 128259  # Start of Human
EOT_TOKEN_ID = 128009  # Llama end-of-turn
EOH_TOKEN_ID = 128260  # End of Human
SOAI_TOKEN_ID = 128261  # Start of AI
SOA_TOKEN_ID = 128257  # Start of Audio / Speech
EOS_TOKEN_ID = 128258  # End of Speech
CODE_OFFSET = 128266
CODES_PER_FRAME = 7
CODEBOOK_SIZE = 4096


def extract_orpheus_snac_layers(token_ids: list[int]) -> tuple[list[int], list[int], list[int]]:
    """Extract and de-interleave SNAC 3-layer codebook sequences from Orpheus output tokens.

    Slices tokens strictly after the last ``SOA_TOKEN_ID`` (128257), strips any
    trailing ``EOS_TOKEN_ID`` (128258) / partial 7-token frame, and applies
    Canopy Labs' per-position codebook offsets (``k * 4096`` for ``k in 0..6``).
    """
    soa_pos = -1
    for idx, tok in enumerate(token_ids):
        if tok == SOA_TOKEN_ID:
            soa_pos = idx
    audio_slice = token_ids[soa_pos + 1 :] if soa_pos >= 0 else list(token_ids)
    filtered = [t for t in audio_slice if t >= CODE_OFFSET and t != EOS_TOKEN_ID]
    n_frames = len(filtered) // CODES_PER_FRAME
    if n_frames <= 0:
        return [], [], []

    layer0: list[int] = []
    layer1: list[int] = []
    layer2: list[int] = []
    for frame in range(n_frames):
        base = frame * CODES_PER_FRAME
        vals = [filtered[base + k] - CODE_OFFSET - k * CODEBOOK_SIZE for k in range(CODES_PER_FRAME)]
        if any(v < 0 or v >= CODEBOOK_SIZE for v in vals):
            continue
        layer0.append(vals[0])
        layer1.append(vals[1])
        layer2.append(vals[2])
        layer2.append(vals[3])
        layer1.append(vals[4])
        layer2.append(vals[5])
        layer2.append(vals[6])
    return layer0, layer1, layer2


class OrpheusPlugin(TTSSidecarPlugin):
    engine = "orpheus"
    sample_rate = 24000

    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None
        self._snac: Any = None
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
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32

        llm_src, llm_local = resolve_local_model_source(models_dir, model_key, hf_repo_id)
        snac_repo = secondary_hf_repo_id or "hubertsiuzdak/snac_24khz"
        snac_src, snac_local = resolve_local_model_source(
            models_dir, model_key, snac_repo, suffix="-secondary"
        )

        self._tokenizer = AutoTokenizer.from_pretrained(llm_src, local_files_only=llm_local)
        self._model = AutoModelForCausalLM.from_pretrained(
            llm_src,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=llm_local,
        ).to(self._device)
        self._model.eval()

        self._snac = SNAC.from_pretrained(snac_src, local_files_only=snac_local).eval().to(self._device)

    def _synthesize_segment(self, text: str, voice: str) -> bytes:
        import torch

        prompt = f"{voice}: {text}"
        # Keep Llama BOS (128000) and append [EOT, EOH, SOAI, SOA] matching
        # Canopy Labs' OrpheusModel._format_prompt() exact token framing;
        # omitting BOS or SOAI/SOA causes hallucinated opening audio.
        text_ids = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(
            self._device
        )
        start = torch.tensor([[SOH_TOKEN_ID]], dtype=torch.int64, device=self._device)
        end = torch.tensor(
            [[EOT_TOKEN_ID, EOH_TOKEN_ID, SOAI_TOKEN_ID, SOA_TOKEN_ID]],
            dtype=torch.int64,
            device=self._device,
        )
        input_ids = torch.cat([start, text_ids, end], dim=1)
        attention_mask = torch.ones_like(input_ids)

        max_new = min(4096, max(700, len(text) * 28))
        with torch.inference_mode():
            generated = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                repetition_penalty=1.1,
                eos_token_id=EOS_TOKEN_ID,
            )

        out_tokens = generated[0].tolist()
        l0, l1, l2 = extract_orpheus_snac_layers(out_tokens)
        if not l0:
            raise PluginError("Orpheus produced no valid SNAC audio frames")

        codes = [
            torch.tensor([l0], dtype=torch.int64, device=self._device),
            torch.tensor([l1], dtype=torch.int64, device=self._device),
            torch.tensor([l2], dtype=torch.int64, device=self._device),
        ]
        with torch.inference_mode():
            audio = self._snac.decode(codes)
        return float_to_int16_pcm(audio)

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
        chunks = chunk_sentences(text, max_chars=320)
        pcm_parts = [self._synthesize_segment(c, voice or "tara") for c in chunks]
        return crossfade_pcm_int16(pcm_parts, self.sample_rate, fade_ms=20.0)


def create_plugin() -> TTSSidecarPlugin:
    return OrpheusPlugin()
