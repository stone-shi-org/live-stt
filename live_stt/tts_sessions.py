"""Thread-safe counters, active request list, and bounded recent-request log
for TTS synthesis HTTP requests (``POST /v1/audio/speech`` and
``POST /v1/audio/speech/dialogue``).

Follows the exact pattern set by ``live_stt/diarize_sessions.py`` and
``live_stt/transcribe_sessions.py``. Never stores user text or prompt content.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import deque


class TTSSessionTracker:
    RECENT_MAXLEN = 20

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.completed_total = 0
        self.failed_total = 0
        self.rejected_vram_total = 0
        self.rejected_capacity_total = 0
        self._ids = itertools.count(1)
        # request_id -> {"started_at": monotonic seconds, "model": str, "voice": str, "device": str, "mode": str}
        self._active_requests: dict[int, dict[str, object]] = {}
        self._recent: deque[dict[str, object]] = deque(maxlen=self.RECENT_MAXLEN)

    def start(
        self,
        *,
        model: str = "unknown",
        voice: str = "unknown",
        device: str = "unknown",
        mode: str = "single",
    ) -> int:
        """Call once the request has passed validation/admission, right
        before beginning synthesis -- ``active`` reflects real work in flight."""
        with self._lock:
            self.active += 1
            request_id = next(self._ids)
            self._active_requests[request_id] = {
                "started_at": time.monotonic(),
                "model": model,
                "voice": voice,
                "device": device,
                "mode": mode,
            }
        return request_id

    def finish(self, request_id: int, *, ok: bool) -> None:
        with self._lock:
            self.active = max(0, self.active - 1)
            self._active_requests.pop(request_id, None)
            if ok:
                self.completed_total += 1
            else:
                self.failed_total += 1

    def record_rejected_vram(self) -> None:
        """A request rejected before ``start()`` (or during sidecar admission) for insufficient VRAM."""
        with self._lock:
            self.rejected_vram_total += 1

    def record_rejected_capacity(self) -> None:
        """A request rejected before ``start()`` for insufficient capacity."""
        with self._lock:
            self.rejected_capacity_total += 1

    def record_recent(
        self,
        *,
        model: str,
        mode: str,
        outcome: str,
        duration_s: float,
        audio_seconds: float | None = None,
        input_chars: int | None = None,
        speaker_count: int = 1,
        device: str = "cpu",
    ) -> None:
        """Append a usage-only TTS request summary (model, mode, duration, no user text)."""
        rtf = (
            round(duration_s / audio_seconds, 3)
            if audio_seconds is not None and audio_seconds > 0
            else None
        )
        entry: dict[str, object] = {
            "model": model,
            "mode": mode if mode in ("single", "dialogue") else "single",
            "outcome": outcome,
            "duration_s": round(max(0.0, duration_s), 3),
            "audio_seconds": round(audio_seconds, 3) if audio_seconds is not None else None,
            "rtf": rtf,
            "input_chars": int(input_chars) if input_chars is not None else None,
            "speaker_count": int(speaker_count),
            "device": device if device in ("cuda", "cpu") else "cpu",
            "finished_at": round(time.time(), 3),
        }
        with self._lock:
            self._recent.appendleft(entry)

    def snapshot_active(self) -> list[dict[str, object]]:
        """Currently in-flight requests, oldest first, for ``/api/stats`` and
        the admin dashboard. ``elapsed_sec`` is computed fresh on every call."""
        now = time.monotonic()
        with self._lock:
            items = sorted(self._active_requests.items())
            return [
                {
                    "id": request_id,
                    "elapsed_sec": round(now - float(info["started_at"]), 1),
                    "model": info["model"],
                    "voice": info["voice"],
                    "device": info["device"],
                    "mode": info["mode"],
                }
                for request_id, info in items
            ]

    def snapshot_recent(self) -> list[dict[str, object]]:
        """Most recent finished TTS requests, newest first (usage numbers only, no text)."""
        with self._lock:
            return [dict(e) for e in self._recent]
