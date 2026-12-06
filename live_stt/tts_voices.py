"""Reference voice clip store for cloning and multi-speaker TTS anchors (LS-21).

Engines that support zero-shot voice cloning or multi-speaker timbre anchoring
(``qwen3-tts-1.7b``, ``chatterbox``, ``dia-1.6b``, ``moss-ttsd-8b``,
``vibevoice-7b``) consume 3-15 second reference clips identified by a stable
``voice`` ID string so callers never need to upload raw WAV bytes on every
synthesis call.

Storage layout & read-only ``/models`` resilience:
- Primary directory: ``<models_dir>/tts-voices/`` (default ``/models/tts-voices/``).
  Takes precedence on ID collision so volume-mounted presets override uploads.
- Fallback writable directory: ``<data_dir>/tts-voices/`` (default
  ``/app/data/tts-voices/``), used when ``/models`` is mounted ``:ro`` as in the
  default ``docker-compose.yml``.
- If ``Settings.tts_voices_dir`` is explicitly configured, it is scanned first
  and preferred for writes.

Each voice clip ``<voice_id>`` stores:
- ``<voice_id>.wav`` -- PCM WAV (1-30 s, validated with stdlib ``wave``)
- Optional ``<voice_id>.json`` -- ``{"transcript": "...", "language": "en", ...}``
  (transcript is used by Dia-1.6B, Qwen3-TTS-Base, and MOSS-TTSD voice cloning).
"""

from __future__ import annotations

import io
import json
import os
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from live_stt.logging_config import get_logger

logger = get_logger("tts_voices")

VOICE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
MAX_VOICE_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
MIN_VOICE_DURATION_SEC = 0.5
MAX_VOICE_DURATION_SEC = 30.0


class VoiceClipError(ValueError):
    """Invalid voice ID, unsupported WAV, or unwritable storage."""


@dataclass(frozen=True, slots=True)
class ReferenceVoice:
    id: str
    wav_path: str
    duration_sec: float
    sample_rate: int
    channels: int
    transcript: str | None
    language: str | None
    description: str | None
    source: str  # "custom" | "models" | "data"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "duration_sec": round(self.duration_sec, 2),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "has_transcript": bool(self.transcript),
            "transcript": self.transcript,
            "language": self.language,
            "description": self.description,
            "source": self.source,
        }


def validate_voice_id(voice_id: str) -> str:
    cleaned = (voice_id or "").strip()
    if not VOICE_ID_RE.match(cleaned):
        raise VoiceClipError(
            f"invalid voice_id {voice_id!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,63}}$"
        )
    return cleaned


def _data_dir_from_settings(settings: Any) -> Path:
    db_path = getattr(settings, "db_path", None)
    if db_path and db_path != ":memory:":
        return Path(db_path).resolve().parent
    deps_dir = getattr(settings, "tts_deps_dir", None)
    if deps_dir:
        return Path(deps_dir).resolve().parent
    return Path("/app/data")


def voice_search_dirs(settings: Any) -> list[tuple[str, Path]]:
    """Return ordered ``(source_label, directory)`` pairs scanned for clips."""
    dirs: list[tuple[str, Path]] = []
    seen: set[str] = set()

    def _add(label: str, path: Path) -> None:
        key = str(path)
        if key not in seen:
            seen.add(key)
            dirs.append((label, path))

    explicit = getattr(settings, "tts_voices_dir", None)
    if explicit:
        _add("custom", Path(explicit))
    models_dir = getattr(settings, "models_dir", None)
    if models_dir:
        _add("models", Path(models_dir) / "tts-voices")
    _add("data", _data_dir_from_settings(settings) / "tts-voices")
    return dirs


def _dir_is_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write-probe-{os.getpid()}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def writable_voices_dir(settings: Any) -> tuple[str, Path]:
    """Choose the first writable directory in search order (custom -> models -> data)."""
    for label, directory in voice_search_dirs(settings):
        if _dir_is_writable(directory):
            return label, directory
    raise VoiceClipError("no writable tts-voices directory available (checked models_dir and data dir)")


def _inspect_wav_bytes(data: bytes) -> tuple[float, int, int]:
    if not data:
        raise VoiceClipError("uploaded voice clip is empty")
    if len(data) > MAX_VOICE_UPLOAD_BYTES:
        raise VoiceClipError(
            f"uploaded voice clip exceeds {MAX_VOICE_UPLOAD_BYTES // (1024 * 1024)} MiB limit"
        )
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            nframes = wf.getnframes()
    except (wave.Error, EOFError) as exc:
        raise VoiceClipError(f"voice clip must be a valid PCM WAV file: {exc}") from exc
    if channels <= 0 or sampwidth <= 0 or sample_rate <= 0:
        raise VoiceClipError("WAV header has invalid channels/sample width/sample rate")
    duration_sec = nframes / float(sample_rate)
    if duration_sec < MIN_VOICE_DURATION_SEC:
        raise VoiceClipError(
            f"voice clip is too short ({duration_sec:.2f}s < {MIN_VOICE_DURATION_SEC:.1f}s minimum)"
        )
    if duration_sec > MAX_VOICE_DURATION_SEC:
        raise VoiceClipError(
            f"voice clip is too long ({duration_sec:.2f}s > {MAX_VOICE_DURATION_SEC:.0f}s maximum)"
        )
    return duration_sec, sample_rate, channels


def _read_voice_from_disk(wav_path: Path, source: str) -> ReferenceVoice | None:
    voice_id = wav_path.stem
    if not VOICE_ID_RE.match(voice_id):
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            nframes = wf.getnframes()
        duration_sec = nframes / float(sample_rate) if sample_rate else 0.0
    except (wave.Error, EOFError, OSError):
        return None

    transcript: str | None = None
    language: str | None = None
    description: str | None = None
    meta_path = wav_path.with_suffix(".json")
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                t = meta.get("transcript")
                transcript = str(t).strip() if t else None
                lang = meta.get("language")
                language = str(lang).strip() if lang else None
                desc = meta.get("description")
                description = str(desc).strip() if desc else None
        except (OSError, ValueError):
            pass
    elif wav_path.with_suffix(".txt").is_file():
        try:
            txt = wav_path.with_suffix(".txt").read_text(encoding="utf-8").strip()
            transcript = txt or None
        except OSError:
            pass

    return ReferenceVoice(
        id=voice_id,
        wav_path=str(wav_path),
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        channels=channels,
        transcript=transcript,
        language=language,
        description=description,
        source=source,
    )


def list_voices(settings: Any) -> list[ReferenceVoice]:
    """List all valid reference voice clips across configured directories.

    Earlier directories in ``voice_search_dirs`` win on ID collision.
    """
    found: dict[str, ReferenceVoice] = {}
    for source, directory in voice_search_dirs(settings):
        if not directory.is_dir():
            continue
        try:
            entries = sorted(directory.glob("*.wav"))
        except OSError:
            continue
        for wav_path in entries:
            voice_id = wav_path.stem
            if voice_id in found:
                continue
            voice = _read_voice_from_disk(wav_path, source)
            if voice is not None:
                found[voice_id] = voice
    return [found[k] for k in sorted(found)]


def resolve_voice_clip(settings: Any, voice_id: str | None) -> ReferenceVoice | None:
    """Return the ``ReferenceVoice`` for ``voice_id`` if a clip exists on disk, else None."""
    if not voice_id or not VOICE_ID_RE.match(voice_id):
        return None
    for source, directory in voice_search_dirs(settings):
        wav_path = directory / f"{voice_id}.wav"
        if wav_path.is_file():
            voice = _read_voice_from_disk(wav_path, source)
            if voice is not None:
                return voice
    return None


def save_voice_clip(
    settings: Any,
    *,
    voice_id: str,
    wav_bytes: bytes,
    transcript: str | None = None,
    language: str | None = None,
    description: str | None = None,
) -> ReferenceVoice:
    """Validate and save a reference WAV clip (+ optional metadata JSON)."""
    clean_id = validate_voice_id(voice_id)
    duration_sec, sample_rate, channels = _inspect_wav_bytes(wav_bytes)
    source, target_dir = writable_voices_dir(settings)

    wav_path = target_dir / f"{clean_id}.wav"
    tmp_wav = target_dir / f".{clean_id}.wav.tmp"
    try:
        tmp_wav.write_bytes(wav_bytes)
        tmp_wav.replace(wav_path)
    except OSError as exc:
        tmp_wav.unlink(missing_ok=True)
        raise VoiceClipError(f"failed to write voice clip to {wav_path}: {exc}") from exc

    meta_path = target_dir / f"{clean_id}.json"
    clean_transcript = (transcript or "").strip() or None
    clean_language = (language or "").strip() or None
    clean_description = (description or "").strip() or None
    meta = {
        "id": clean_id,
        "duration_sec": round(duration_sec, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "transcript": clean_transcript,
        "language": clean_language,
        "description": clean_description,
    }
    try:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        logger.warning("saved %s but failed to write metadata json: %s", wav_path, exc)

    return ReferenceVoice(
        id=clean_id,
        wav_path=str(wav_path),
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        channels=channels,
        transcript=clean_transcript,
        language=clean_language,
        description=clean_description,
        source=source,
    )


def delete_voice_clip(settings: Any, voice_id: str) -> str:
    """Delete a reference voice clip by ID. Raises VoiceClipError if invalid,
    FileNotFoundError if absent, or PermissionError if only in read-only storage."""
    clean_id = validate_voice_id(voice_id)
    found_readonly = False
    for _, directory in voice_search_dirs(settings):
        wav_path = directory / f"{clean_id}.wav"
        if not wav_path.is_file():
            continue
        try:
            wav_path.unlink()
            wav_path.with_suffix(".json").unlink(missing_ok=True)
            wav_path.with_suffix(".txt").unlink(missing_ok=True)
            return str(wav_path)
        except OSError:
            found_readonly = True
    if found_readonly:
        raise PermissionError(f"voice {clean_id!r} lives in a read-only directory and cannot be deleted via API")
    raise FileNotFoundError(f"reference voice {clean_id!r} not found")
