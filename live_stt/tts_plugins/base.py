"""Shared base class and pure audio/dialogue utilities for GPU TTS sidecar plugins.

Deliberately stdlib-only (numpy/torch imported lazily inside methods when needed)
so both the server process (for unit tests) and isolated per-engine venvs can
import this module cleanly with zero host dependency leakage.
"""

from __future__ import annotations

import array
import os
import re
from pathlib import Path
from typing import Any, Iterator

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+|\n+")


class PluginError(RuntimeError):
    """Synthesis failed inside a TTS sidecar plugin."""


class PluginBadRequest(ValueError):
    """Caller passed an invalid request to a TTS sidecar plugin."""


class TTSSidecarPlugin:
    """Common interface implemented by all 6 LS-21 GPU TTS plugins."""

    engine: str = ""
    sample_rate: int = 24000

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
        raise NotImplementedError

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
        raise NotImplementedError(f"{self.engine} does not support single-turn synthesis")

    def synthesize_single_stream(
        self,
        *,
        text: str,
        voice: str,
        voice_clip_path: str | None = None,
        voice_clip_transcript: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> Iterator[bytes]:
        for chunk in chunk_sentences(text):
            pcm = self.synthesize_single(
                text=chunk,
                voice=voice,
                voice_clip_path=voice_clip_path,
                voice_clip_transcript=voice_clip_transcript,
                instructions=instructions,
                language=language,
                speed=speed,
            )
            if pcm:
                yield pcm

    def synthesize_dialogue(
        self,
        *,
        speakers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
        instructions: str | None = None,
    ) -> bytes:
        raise NotImplementedError(f"{self.engine} does not support multi-speaker dialogue synthesis")

    def current_vram_mb(self) -> int | None:
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.memory_allocated() // (1024 * 1024))
        except Exception:
            pass
        return None


def chunk_sentences(text: str, max_chars: int = 420) -> list[str]:
    """Split text into sentence-level chunks bounded to ``max_chars``."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    raw = [c.strip() for c in _SENTENCE_SPLIT_RE.split(stripped) if c.strip()]
    chunks: list[str] = []
    for seg in raw:
        if len(seg) <= max_chars:
            chunks.append(seg)
            continue
        words = seg.split()
        cur: list[str] = []
        cur_len = 0
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > max_chars:
                chunks.append(" ".join(cur))
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            chunks.append(" ".join(cur))
    return chunks or [stripped]


def merge_consecutive_turns(turns: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Merge adjacent turns spoken by the same speaker ID.

    Dia 1.6B degrades on consecutive identical speaker tags (``[S1] ... [S1]``);
    merging adjacent same-speaker turns also produces cleaner prosody on
    MOSS-TTSD and VibeVoice.
    """
    merged: list[dict[str, str]] = []
    for turn in turns:
        spk = str(turn["speaker"]).strip()
        txt = str(turn["text"]).strip()
        if not txt:
            continue
        if merged and merged[-1]["speaker"] == spk:
            merged[-1]["text"] = f"{merged[-1]['text']} {txt}"
        else:
            merged.append({"speaker": spk, "text": txt})
    return merged


def partition_dialogue_turns(
    turns: list[dict[str, str]],
    *,
    max_words: int = 65,
) -> list[list[dict[str, str]]]:
    """Partition dialogue turns into turn-aligned windows capped around ``max_words``.

    Never drops a turn; if a single turn exceeds ``max_words`` it forms its own
    window (or is split on sentence boundaries if > 2x ``max_words``).
    """
    windows: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    current_words = 0

    for turn in turns:
        text = turn["text"].strip()
        words = text.split()
        if not words:
            continue
        if len(words) > max_words * 2:
            if current:
                windows.append(current)
                current = []
                current_words = 0
            for sub in chunk_sentences(text, max_chars=max(120, max_words * 6)):
                windows.append([{"speaker": turn["speaker"], "text": sub}])
            continue

        if current and current_words + len(words) > max_words:
            windows.append(current)
            current = [turn]
            current_words = len(words)
        else:
            current.append(turn)
            current_words += len(words)

    if current:
        windows.append(current)
    return windows


def float_to_int16_pcm(waveform: Any) -> bytes:
    """Convert a float32/float64 torch Tensor, numpy ndarray, or sequence in [-1, 1]
    into mono little-endian int16 PCM bytes."""
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu().float().numpy()
    try:
        import numpy as np

        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim > 1:
            # Collapse (C, T) or (B, C, T) to 1-D mono
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 2:
                arr = arr.mean(axis=0) if arr.shape[0] <= 4 else arr.mean(axis=-1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            arr = arr / peak
        int16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
        return int16.tobytes()
    except ImportError:
        out = array.array("h")
        for sample in waveform:
            val = max(-1.0, min(1.0, float(sample)))
            out.append(int(round(val * 32767.0)))
        if os.sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()


def crossfade_pcm_int16(
    chunks: list[bytes],
    sample_rate: int,
    *,
    fade_ms: float = 30.0,
) -> bytes:
    """Concatenate mono int16 LE PCM chunks with a linear crossfade at seams."""
    non_empty = [c for c in chunks if c]
    if not non_empty:
        return b""
    if len(non_empty) == 1:
        return non_empty[0]

    fade_samples = max(0, int(round(sample_rate * fade_ms / 1000.0)))
    acc = array.array("h")
    acc.frombytes(non_empty[0])

    for nxt_bytes in non_empty[1:]:
        nxt = array.array("h")
        nxt.frombytes(nxt_bytes)
        overlap = min(fade_samples, len(acc), len(nxt))
        if overlap <= 1:
            acc.extend(nxt)
            continue
        start = len(acc) - overlap
        denom = float(overlap - 1)
        for i in range(overlap):
            w_out = (overlap - 1 - i) / denom
            w_in = i / denom
            blended = int(round(acc[start + i] * w_out + nxt[i] * w_in))
            acc[start + i] = max(-32768, min(32767, blended))
        acc.extend(nxt[overlap:])

    return acc.tobytes()


def resolve_local_model_source(
    models_dir: str,
    model_key: str,
    hf_repo_id: str,
    *,
    suffix: str = "",
) -> tuple[str, bool]:
    """Return ``(model_path_or_repo_id, local_files_only)``.

    Prefers pre-downloaded weights under ``<models_dir>/tts/<model_key><suffix>/``
    (offline load, zero outbound HF requests) when present and non-empty;
    otherwise returns ``(hf_repo_id, False)`` so ``huggingface_hub`` resolves
    through ``HF_HOME``.
    """
    local_dir = Path(models_dir) / "tts" / f"{model_key}{suffix}"
    if local_dir.is_dir():
        try:
            if any(local_dir.iterdir()):
                return str(local_dir), True
        except OSError:
            pass
    return hf_repo_id, False
