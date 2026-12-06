"""Shared GPU TTS sidecar lifecycle manager with VRAM admission & preemption (LS-21).

Manages the 6 RTX-3090-class GPU TTS engines (``orpheus``, ``qwen3_tts``,
``chatterbox``, ``dia``, ``moss_ttsd``, ``vibevoice``) behind one uniform
loopback HTTP sidecar contract (``live_stt/tts_sidecar_server.py``), modelled
directly on ``live_stt/nemotron.py``'s ``NemotronService``:

- **Isolated per-engine venvs**: each sidecar is spawned with its activated
  backend's ``<path>/venv/bin/python`` (installed via ``live_stt/backends/``)
  so mutually incompatible ML/transformers pins never collide.
- **Lazy load + configurable idle unload**: sidecars spawn on first request and
  ``SIGTERM`` their process group after ``tts_sidecar_idle_timeout_sec``,
  returning 100% of VRAM to the OS.
- **Non-exclusive GPU engines** (``orpheus-3b``, ``qwen3-tts-1.7b``,
  ``chatterbox``, ``dia-1.6b``): reserve measured VRAM via ``vram.admit()``;
  over-budget bursts fail fast with ``TTSSidecarVramBusy`` (HTTP 503 +
  ``Retry-After``) rather than triggering CUDA OOM.
- **Exclusive-VRAM GPU engines** (``moss-ttsd-8b``, ``vibevoice-7b``): use
  ``vram.admit_exclusive()`` + FIFO queue + ``vram.has_other_gpu_work()``.
  Live gRPC ASR calls keep priority via ``preempt_and_admit()``: a busy
  exclusive TTS sidecar is ``SIGTERM``/``SIGKILL``'d (process-group kill,
  < 3 s VRAM return), the live call is admitted, and the interrupted dialogue
  job re-queues at the head of the queue to run again once the GPU is free.
"""

from __future__ import annotations

import atexit
import itertools
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from live_stt import gpu, metrics, tts_models, vram
from live_stt.logging_config import get_logger
from live_stt.tts_models import TTSModelSpec

logger = get_logger("tts_sidecar")

READY_PATH = "/ready"
SYNTH_PATH = "/synthesize"
DIALOGUE_PATH = "/synthesize_dialogue"

# Short SIGTERM grace on live-call preemption (matching Nemotron LS-19: a busy
# GPU process may not exit promptly on SIGTERM, so escalate to SIGKILL fast).
PREEMPT_TERM_GRACE_SEC = 0.5
RETRY_AFTER_VRAM_BUSY_SEC = 15
RETRY_AFTER_CRASH_SEC = 30
RETRY_AFTER_TIMEOUT_SEC = 60
_WAIT_POLL_SEC = 0.5
_ADMIT_RETRY_SEC = 1.0


# --------------------------------------------------------------------------- #
# Typed errors -> HTTP status + Retry-After (mapped in live_stt/tts_http.py)


class TTSSidecarError(RuntimeError):
    status = 503
    retry_after_sec: int | None = None

    def __init__(self, message: str, *, retry_after_sec: int | None = None) -> None:
        super().__init__(message)
        if retry_after_sec is not None:
            self.retry_after_sec = retry_after_sec


class TTSSidecarUnavailable(TTSSidecarError):
    """Engine not installed/activated or hardware unsupported. 503, no Retry-After."""


class TTSSidecarVramBusy(TTSSidecarError):
    """Insufficient free VRAM for a non-exclusive GPU TTS request. 503 + Retry-After."""

    retry_after_sec = RETRY_AFTER_VRAM_BUSY_SEC


class TTSSidecarRetryable(TTSSidecarError):
    """Sidecar crashed or failed transiently mid-request. 503 + Retry-After."""

    retry_after_sec = RETRY_AFTER_CRASH_SEC


class TTSSidecarTimeout(TTSSidecarError):
    """Queued/preempted exclusive-VRAM TTS job exceeded deadline. 503 + Retry-After."""

    retry_after_sec = RETRY_AFTER_TIMEOUT_SEC


class TTSSidecarBadRequest(TTSSidecarError):
    status = 400


class _SidecarFailure(Exception):
    def __init__(self, message: str, *, crashed: bool = False, timed_out: bool = False) -> None:
        super().__init__(message)
        self.crashed = crashed
        self.timed_out = timed_out


class _Preempted(Exception):
    pass


# --------------------------------------------------------------------------- #
# Internal state records


@dataclass(eq=False)
class _TTSJob:
    id: int
    engine: str
    model_key: str
    exclusive: bool
    deadline: float
    budget_sec: float
    preempted: bool = False
    attempts: int = 0


@dataclass
class _SidecarProc:
    popen: subprocess.Popen
    port: int
    engine: str
    model_key: str
    sample_rate: int
    exclusive: bool
    vram_mb: int
    workdir: str
    reservation: vram.Admission | None = None


@dataclass
class _EngineStats:
    loads_total: int = 0
    preemptions_total: int = 0
    requeues_total: int = 0
    crashes_total: int = 0
    timeouts_total: int = 0
    vram_mb: int | None = None
    last_rtf: float | None = None
    last_error: str | None = None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _log_tail(workdir: str, limit: int = 2000) -> str:
    try:
        data = (Path(workdir) / "server.log").read_bytes()
    except OSError:
        return ""
    return data[-limit:].decode("utf-8", "replace")


def _writable_hf_home(settings: Any) -> str:
    """Prefer <models_dir>/hf-cache when /models is writable (volume
    ai_live-stt-models), else fall back to /app/data/hf-cache or existing
    HF_HOME so read-only /models mounts never fail with EROFS."""
    models_dir = getattr(settings, "tts_models_dir", None) or getattr(settings, "models_dir", "/models")
    cand = Path(models_dir) / "hf-cache"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        probe = cand / f".probe-{os.getpid()}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return str(cand)
    except OSError:
        pass
    if os.environ.get("HF_HOME"):
        return os.environ["HF_HOME"]
    db_path = getattr(settings, "db_path", None)
    if db_path and db_path != ":memory:":
        return str(Path(db_path).resolve().parent / "hf-cache")
    return "/app/data/hf-cache"


def _sidecar_server_script() -> str:
    return str(Path(__file__).resolve().parent / "tts_sidecar_server.py")


# --------------------------------------------------------------------------- #
# Manager


class TTSSidecarManager:
    STATES = ("unloaded", "loading", "ready", "busy")

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.RLock())
        self._proc: _SidecarProc | None = None
        self._loading = False
        self._loading_engine: str | None = None
        self._loading_model_key: str | None = None
        self._loading_exclusive = False
        self._load_preempted = False
        self._running: dict[int, _TTSJob] = {}
        self._queue: deque[_TTSJob] = deque()
        self._ids = itertools.count(1)
        self._suspended = 0
        self._idle_since: float | None = None
        self._idle_timer: threading.Timer | None = None
        self._idle_token = 0
        self._stats: dict[str, _EngineStats] = {
            eng: _EngineStats() for eng in sorted(tts_models.GPU_SIDECAR_ENGINES)
        }

    # -- introspection ------------------------------------------------------ #

    def _alive_locked(self) -> bool:
        return self._proc is not None and self._proc.popen.poll() is None

    def _stats_for_locked(self, engine: str) -> _EngineStats:
        st = self._stats.get(engine)
        if st is None:
            st = _EngineStats()
            self._stats[engine] = st
        return st

    def _engine_state_locked(self, engine: str) -> str:
        if self._loading and self._loading_engine == engine:
            return "loading"
        if self._proc is not None and self._alive_locked() and self._proc.engine == engine:
            return "busy" if self._running else "ready"
        return "unloaded"

    def _update_metrics_locked(self) -> None:
        for eng in tts_models.GPU_SIDECAR_ENGINES:
            cur = self._engine_state_locked(eng)
            for s in self.STATES:
                metrics.tts_sidecar_state.labels(engine=eng, state=s).set(1 if s == cur else 0)
            q_depth = sum(1 for j in self._queue if j.engine == eng)
            metrics.tts_queue_depth.labels(engine=eng).set(q_depth)
            if cur == "unloaded":
                metrics.tts_sidecar_vram_mb.labels(engine=eng).set(0)
            elif self._proc is not None and self._proc.engine == eng:
                st = self._stats_for_locked(eng)
                metrics.tts_sidecar_vram_mb.labels(engine=eng).set(
                    st.vram_mb if st.vram_mb is not None else self._proc.vram_mb
                )

    def is_exclusive_active(self) -> bool:
        """True when an exclusive-VRAM TTS sidecar is running a job or loading one."""
        with self._cond:
            if self._loading and self._loading_exclusive:
                return True
            if self._proc is not None and self._alive_locked() and self._proc.exclusive and self._running:
                return True
            return any(j.exclusive for j in self._running.values())

    def is_model_loaded(self, model_key: str) -> bool:
        with self._cond:
            return (
                self._proc is not None
                and self._alive_locked()
                and self._proc.model_key == model_key
            )

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Per-engine status snapshot for ``/api/stats["tts"]["sidecars"]``."""
        now = time.monotonic()
        with self._cond:
            out: dict[str, dict[str, Any]] = {}
            alive = self._alive_locked()
            for eng in sorted(tts_models.GPU_SIDECAR_ENGINES):
                spec = tts_models.by_engine(eng)
                st = self._stats_for_locked(eng)
                cur_state = self._engine_state_locked(eng)
                is_loaded_proc = alive and self._proc is not None and self._proc.engine == eng
                idle_sec = (
                    round(max(0.0, now - self._idle_since), 1)
                    if is_loaded_proc and not self._running and self._idle_since is not None
                    else None
                )
                out[eng] = {
                    "model": spec.key,
                    "state": cur_state,
                    "device": "cuda",
                    "exclusive_vram": spec.exclusive_vram,
                    "pid": self._proc.popen.pid if is_loaded_proc and self._proc is not None else None,
                    "vram_mb": (
                        st.vram_mb
                        if (is_loaded_proc and st.vram_mb is not None)
                        else (self._proc.vram_mb if is_loaded_proc and self._proc is not None else 0)
                    ),
                    "idle_sec": idle_sec,
                    "queue_depth": sum(1 for j in self._queue if j.engine == eng),
                    "running_jobs": sum(1 for j in self._running.values() if j.engine == eng),
                    "loads_total": st.loads_total,
                    "preemptions_total": st.preemptions_total,
                    "requeues_total": st.requeues_total,
                    "crashes_total": st.crashes_total,
                    "timeouts_total": st.timeouts_total,
                    "last_rtf": round(st.last_rtf, 3) if st.last_rtf is not None else None,
                    "last_error": st.last_error,
                }
            return out

    def aggregate_queue_depth(self) -> int:
        with self._cond:
            return len(self._queue)

    def aggregate_preemptions_total(self) -> int:
        with self._cond:
            return sum(st.preemptions_total for st in self._stats.values())

    def warmed_snapshot(self) -> list[dict[str, Any]]:
        """Entry for ``admin_http._build_warmed_workers_snapshot`` when loaded."""
        now = time.monotonic()
        with self._cond:
            if not self._alive_locked() or self._proc is None:
                return []
            idle_sec = (
                round(max(0.0, now - self._idle_since), 1)
                if not self._running and self._idle_since is not None
                else 0.0
            )
            return [
                {
                    "service": "TTS Sidecar",
                    "model": self._proc.model_key,
                    "pid": self._proc.popen.pid,
                    "idle_sec": idle_sec,
                    "device": "GPU",
                    "busy": bool(self._running) or self._loading,
                }
            ]

    # -- runtime resolution & activation hooks ------------------------------ #

    @staticmethod
    def resolve_runtime(settings: Any, spec: TTSModelSpec) -> tuple[str, str]:
        """Return ``(venv_python, server_script)`` for ``spec``.

        Requires the backend ``(spec.engine, "cuda")`` to be installed AND
        activated in SQLite (LS-5 / LS-20), AND for the current host hardware
        to still satisfy LS-20 activation support.
        """
        from live_stt.backends import installer

        active = installer.get_active_backend(settings.db_path, spec.engine)
        if active is None:
            raise TTSSidecarUnavailable(
                f"TTS backend {spec.engine}:cuda is not installed/activated. "
                f"Install via POST /api/backends/install {{'engine': '{spec.engine}', 'flavor': 'cuda'}} "
                f"and activate via POST /api/backends/activate."
            )
        check = installer.check_activation_support(spec.engine, active.flavor, settings)
        if not check.activatable:
            raise TTSSidecarUnavailable(
                check.unsupported_reason or f"{spec.engine}:{active.flavor} is unsupported on this host"
            )
        py_path = Path(active.path) / "venv" / "bin" / "python"
        if not (py_path.is_file() and os.access(py_path, os.X_OK)):
            raise TTSSidecarUnavailable(
                f"activated backend {spec.engine}:{active.flavor} venv python not found or not executable: {py_path}"
            )
        return str(py_path), _sidecar_server_script()

    @staticmethod
    def _plugin_options(settings: Any, spec: TTSModelSpec) -> dict[str, Any]:
        opts: dict[str, Any] = {}
        if spec.engine == "moss_ttsd":
            opts["quantization"] = getattr(settings, "tts_moss_quantization", "bf16")
        elif spec.engine == "vibevoice":
            opts["quantization"] = getattr(settings, "tts_vibevoice_quantization", "bf16")
            if getattr(settings, "tts_vibevoice_repo", None):
                opts["repo_override"] = settings.tts_vibevoice_repo
        return opts

    def on_backend_activated(self, engine: str, flavor: str) -> bool:
        """Stop an idle sidecar for ``engine`` when its backend changes so the
        next request spawns from the newly activated venv."""
        old: _SidecarProc | None = None
        with self._cond:
            if (
                self._proc is not None
                and self._alive_locked()
                and self._proc.engine == engine
                and not self._running
                and not self._loading
            ):
                old = self._detach_locked("model_switch")
        if old is not None:
            self._terminate(old)
            return True
        return False

    # -- public synthesis entry points -------------------------------------- #

    def synthesize_single(
        self,
        settings: Any,
        spec: TTSModelSpec,
        *,
        text: str,
        voice: str,
        voice_clip_path: str | None = None,
        voice_clip_transcript: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int]:
        """Blocking single-turn synthesis returning ``(pcm_int16_bytes, sample_rate)``."""
        payload = {
            "text": text,
            "voice": voice,
            "voice_clip_path": voice_clip_path,
            "voice_clip_transcript": voice_clip_transcript,
            "instructions": instructions,
            "language": language,
            "speed": speed,
            "stream": False,
        }
        return self._execute_request(settings, spec, path=SYNTH_PATH, payload=payload, mode="single")

    def synthesize_single_stream(
        self,
        settings: Any,
        spec: TTSModelSpec,
        *,
        text: str,
        voice: str,
        voice_clip_path: str | None = None,
        voice_clip_transcript: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> Iterator[tuple[bytes, int]]:
        """Streaming single-turn synthesis yielding ``(pcm_chunk, sample_rate)``."""
        runtime = self.resolve_runtime(settings, spec)
        job, proc, admission = self._acquire_non_exclusive(settings, spec, runtime)
        t0 = time.monotonic()
        total_pcm_bytes = 0
        sr = proc.sample_rate
        ok = False
        try:
            payload = {
                "text": text,
                "voice": voice,
                "voice_clip_path": voice_clip_path,
                "voice_clip_transcript": voice_clip_transcript,
                "instructions": instructions,
                "language": language,
                "speed": speed,
                "stream": True,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{proc.port}{SYNTH_PATH}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=float(settings.tts_exclusive_job_timeout_sec)) as resp:  # noqa: S310
                    hdr_sr = resp.headers.get("X-Sample-Rate")
                    if hdr_sr:
                        sr = int(hdr_sr)
                    read_fn = getattr(resp, "read1", resp.read)
                    pending = b""
                    while True:
                        raw = read_fn(16384)
                        if not raw:
                            break
                        data = pending + raw
                        if len(data) % 2 == 1:
                            pending = data[-1:]
                            data = data[:-1]
                        else:
                            pending = b""
                        if data:
                            total_pcm_bytes += len(data)
                            yield data, sr
                ok = True
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:500].decode("utf-8", "replace")
                if exc.code == 400:
                    raise TTSSidecarBadRequest(detail) from exc
                self._check_crash(proc)
                raise TTSSidecarRetryable(f"TTS sidecar HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, OSError, ValueError) as exc:
                self._check_crash(proc)
                raise TTSSidecarRetryable(f"TTS sidecar stream failed: {exc}") from exc
        finally:
            if admission is not None:
                admission.release()
            if ok and total_pcm_bytes > 0 and sr > 0:
                self._record_timing(spec.engine, "single", time.monotonic() - t0, (total_pcm_bytes // 2) / float(sr))
            with self._cond:
                self._running.pop(job.id, None)
                self._after_job_locked(settings)

    def synthesize_dialogue(
        self,
        settings: Any,
        spec: TTSModelSpec,
        *,
        speakers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
        instructions: str | None = None,
    ) -> tuple[bytes, int]:
        """Blocking multi-speaker dialogue synthesis returning ``(pcm_int16_bytes, sample_rate)``."""
        payload = {
            "speakers": speakers,
            "turns": turns,
            "instructions": instructions,
        }
        return self._execute_request(settings, spec, path=DIALOGUE_PATH, payload=payload, mode="dialogue")

    # -- core execution ----------------------------------------------------- #

    def _execute_request(
        self,
        settings: Any,
        spec: TTSModelSpec,
        *,
        path: str,
        payload: dict[str, Any],
        mode: str,
    ) -> tuple[bytes, int]:
        runtime = self.resolve_runtime(settings, spec)
        if spec.exclusive_vram:
            return self._execute_exclusive(settings, spec, runtime, path=path, payload=payload, mode=mode)
        return self._execute_non_exclusive(settings, spec, runtime, path=path, payload=payload, mode=mode)

    def _acquire_non_exclusive(
        self,
        settings: Any,
        spec: TTSModelSpec,
        runtime: tuple[str, str],
    ) -> tuple[_TTSJob, _SidecarProc, vram.Admission | None]:
        """Acquire the single sidecar turn, VRAM admission, and ready non-exclusive sidecar.

        Because at most one GPU TTS sidecar process exists at a time and requests
        to it are serialized, VRAM admission runs once this job owns the turn
        rather than once per queued waiter -- preventing concurrent retries for
        the same model (e.g. while a cold HF download is in progress) from
        stacking duplicate full-weight reservations and triggering false 503s.
        Over-budget requests still fail immediately via ``vram.admit()`` with
        ``TTSSidecarVramBusy`` (503 + Retry-After) before spawning.
        """
        job = _TTSJob(
            id=next(self._ids),
            engine=spec.engine,
            model_key=spec.key,
            exclusive=False,
            deadline=time.monotonic() + float(settings.tts_exclusive_job_timeout_sec),
            budget_sec=float(settings.tts_exclusive_job_timeout_sec),
        )
        proc, admission = self._ensure_loaded_non_exclusive(job, settings, spec, runtime)
        return job, proc, admission

    def _ensure_loaded_non_exclusive(
        self,
        job: _TTSJob,
        settings: Any,
        spec: TTSModelSpec,
        runtime: tuple[str, str],
    ) -> tuple[_SidecarProc, vram.Admission]:
        while True:
            old: _SidecarProc | None = None
            warm_proc: _SidecarProc | None = None
            with self._cond:
                while self._running or self._loading:
                    if time.monotonic() >= job.deadline:
                        raise TTSSidecarVramBusy(f"TTS sidecar busy waiting for {spec.key}")
                    self._cond.wait(timeout=min(_WAIT_POLL_SEC, max(0.05, job.deadline - time.monotonic())))

                if self._proc is not None and self._alive_locked() and self._proc.model_key == spec.key:
                    # Claim the running slot before releasing _cond so no other
                    # thread or idle-eviction timer can kill self._proc while
                    # vram.admit() checks free VRAM.
                    self._running[job.id] = job
                    self._cancel_idle_locked()
                    self._idle_since = None
                    self._update_metrics_locked()
                    self._cond.notify_all()
                    warm_proc = self._proc
                else:
                    self._loading = True
                    self._loading_engine = spec.engine
                    self._loading_model_key = spec.key
                    self._loading_exclusive = False
                    self._load_preempted = False
                    if self._proc is not None:
                        old = self._detach_locked("model_switch")
                    self._update_metrics_locked()

            if warm_proc is not None:
                admission = vram.admit(
                    settings,
                    model_key=spec.key,
                    model_mb=spec.measured_peak_vram_mb,
                    fallback_mb=settings.tts_vram_mb,
                    already_warm=True,
                )
                if admission.free_mb is not None:
                    metrics.gpu_free_vram_mb.set(admission.free_mb)
                if not admission.ok:
                    with self._cond:
                        self._running.pop(job.id, None)
                        self._after_job_locked(settings)
                    raise TTSSidecarVramBusy(admission.message(spec.key))
                return warm_proc, admission

            # Cold load (or model switch): terminate any prior sidecar first so
            # its VRAM is freed before admission checks the card, then admit
            # before spawning the new sidecar.
            admission = None
            try:
                if old is not None:
                    self._terminate(old)

                admission = vram.admit(
                    settings,
                    model_key=spec.key,
                    model_mb=spec.measured_peak_vram_mb,
                    fallback_mb=settings.tts_vram_mb,
                    already_warm=False,
                )
                if admission.free_mb is not None:
                    metrics.gpu_free_vram_mb.set(admission.free_mb)
                if not admission.ok:
                    raise TTSSidecarVramBusy(admission.message(spec.key))

                proc = self._spawn_and_wait_ready(
                    settings, spec, runtime, admission=None, deadline=job.deadline
                )
            except BaseException:
                if admission is not None:
                    admission.release()
                with self._cond:
                    self._loading = False
                    self._loading_engine = None
                    self._loading_model_key = None
                    self._loading_exclusive = False
                    self._update_metrics_locked()
                    self._cond.notify_all()
                raise

            with self._cond:
                self._loading = False
                self._loading_engine = None
                self._loading_model_key = None
                self._loading_exclusive = False
                if proc is not None and self._proc is proc and self._alive_locked():
                    self._running[job.id] = job
                    self._cancel_idle_locked()
                    self._idle_since = None
                    self._update_metrics_locked()
                    self._cond.notify_all()
                    return proc, admission
                self._update_metrics_locked()
                self._cond.notify_all()
            if admission is not None:
                admission.release()

    def _execute_non_exclusive(
        self,
        settings: Any,
        spec: TTSModelSpec,
        runtime: tuple[str, str],
        *,
        path: str,
        payload: dict[str, Any],
        mode: str,
    ) -> tuple[bytes, int]:
        job, proc, admission = self._acquire_non_exclusive(settings, spec, runtime)
        t0 = time.monotonic()
        try:
            pcm, sr, vram_mb = self._post_pcm(job, proc, path=path, payload=payload)
            if vram_mb is not None:
                with self._cond:
                    self._stats_for_locked(spec.engine).vram_mb = vram_mb
            if sr > 0 and pcm:
                self._record_timing(spec.engine, mode, time.monotonic() - t0, (len(pcm) // 2) / float(sr))
            return pcm, sr
        except _SidecarFailure as exc:
            with self._cond:
                self._stats_for_locked(spec.engine).last_error = str(exc)
            if exc.timed_out:
                raise TTSSidecarTimeout(f"TTS sidecar timed out: {exc}") from exc
            raise TTSSidecarRetryable(f"TTS sidecar failed: {exc}") from exc
        finally:
            if admission is not None:
                admission.release()
            with self._cond:
                self._running.pop(job.id, None)
                self._after_job_locked(settings)

    def _execute_exclusive(
        self,
        settings: Any,
        spec: TTSModelSpec,
        runtime: tuple[str, str],
        *,
        path: str,
        payload: dict[str, Any],
        mode: str,
    ) -> tuple[bytes, int]:
        """LS-19-style queued exclusive-VRAM execution with live-call preemption."""
        budget_sec = float(settings.tts_exclusive_job_timeout_sec)
        job = _TTSJob(
            id=next(self._ids),
            engine=spec.engine,
            model_key=spec.key,
            exclusive=True,
            deadline=time.monotonic() + budget_sec,
            budget_sec=budget_sec,
        )
        with self._cond:
            self._queue.append(job)
            self._update_metrics_locked()
            self._cond.notify_all()
        logger.info("exclusive TTS job %d queued: model=%s mode=%s", job.id, spec.key, mode)
        try:
            while True:
                proc, active_res = self._acquire_exclusive(job, settings, spec, runtime)
                t0 = time.monotonic()
                try:
                    pcm, sr, vram_mb = self._post_pcm(job, proc, path=path, payload=payload)
                except (_SidecarFailure, _Preempted) as exc:
                    requeue = job.preempted or isinstance(exc, _Preempted)
                    if active_res is not None:
                        active_res.release()
                    with self._cond:
                        self._running.pop(job.id, None)
                        st = self._stats_for_locked(spec.engine)
                        if requeue:
                            job.preempted = False
                            job.attempts += 1
                            self._queue.appendleft(job)
                            st.requeues_total += 1
                            metrics.tts_requeues_total.labels(engine=spec.engine).inc()
                        else:
                            st.last_error = str(exc)
                        self._after_job_locked(settings)
                    if requeue:
                        logger.info(
                            "exclusive TTS job %d (%s) re-queued after preemption (attempt %d)",
                            job.id, spec.key, job.attempts + 1,
                        )
                        continue
                    if isinstance(exc, _SidecarFailure) and exc.timed_out:
                        with self._cond:
                            self._stats_for_locked(spec.engine).timeouts_total += 1
                        raise TTSSidecarTimeout(f"TTS exclusive job timed out: {exc}") from exc
                    raise TTSSidecarRetryable(f"TTS sidecar failed: {exc}") from exc
                except BaseException:
                    if active_res is not None:
                        active_res.release()
                    with self._cond:
                        self._running.pop(job.id, None)
                        self._after_job_locked(settings)
                    raise

                # Release active reservation on transition busy -> ready so idle
                # sidecar never blocks vram.has_other_gpu_work() for Nemotron/ASR.
                if active_res is not None:
                    active_res.release()
                if proc.reservation is not None:
                    proc.reservation.release()
                    proc.reservation = None

                with self._cond:
                    st = self._stats_for_locked(spec.engine)
                    if vram_mb is not None:
                        st.vram_mb = vram_mb
                    self._running.pop(job.id, None)
                    self._after_job_locked(settings)

                if sr > 0 and pcm:
                    self._record_timing(spec.engine, mode, time.monotonic() - t0, (len(pcm) // 2) / float(sr))
                return pcm, sr
        finally:
            with self._cond:
                if job in self._queue:
                    self._queue.remove(job)
                self._update_metrics_locked()
                self._cond.notify_all()

    def _acquire_exclusive(
        self,
        job: _TTSJob,
        settings: Any,
        spec: TTSModelSpec,
        runtime: tuple[str, str],
    ) -> tuple[_SidecarProc, vram.Admission | None]:
        """Return ``(proc, active_reservation)`` once ``job`` owns the exclusive sidecar."""
        while True:
            old: _SidecarProc | None = None
            with self._cond:
                while True:
                    now = time.monotonic()
                    if now >= job.deadline:
                        if job in self._queue:
                            self._queue.remove(job)
                        self._stats_for_locked(spec.engine).timeouts_total += 1
                        self._update_metrics_locked()
                        raise TTSSidecarTimeout(
                            f"exclusive TTS job ({spec.key}) waited over {job.budget_sec:.0f}s "
                            "(queued behind other jobs or live calls holding the GPU)"
                        )
                    head = bool(self._queue) and self._queue[0] is job
                    other_gpu = vram.has_other_gpu_work(exclude_model_key=spec.key)
                    if head and not self._suspended and not self._loading and not self._running and not other_gpu:
                        if (
                            self._proc is not None
                            and self._alive_locked()
                            and self._proc.model_key == spec.key
                        ):
                            self._queue.popleft()
                            self._running[job.id] = job
                            self._cancel_idle_locked()
                            self._idle_since = None
                            self._update_metrics_locked()
                            self._cond.notify_all()
                            return self._proc, None
                        break
                    self._cond.wait(timeout=min(_WAIT_POLL_SEC, max(0.05, job.deadline - now)))

                if vram.has_other_gpu_work(exclude_model_key=spec.key):
                    self._cond.wait(timeout=min(_ADMIT_RETRY_SEC, max(0.05, job.deadline - time.monotonic())))
                    continue

                self._loading = True
                self._loading_engine = spec.engine
                self._loading_model_key = spec.key
                self._loading_exclusive = True
                self._load_preempted = False
                if self._proc is not None:
                    old = self._detach_locked("model_switch")
                self._update_metrics_locked()

            if old is not None:
                self._terminate(old)

            need_mb = int(spec.measured_peak_vram_mb or settings.tts_vram_mb)
            admission = vram.admit_exclusive(
                settings,
                model_key=spec.key,
                need_mb=need_mb,
                margin_mb=int(settings.tts_exclusive_vram_margin_mb),
            )
            if admission.free_mb is not None:
                metrics.gpu_free_vram_mb.set(admission.free_mb)
            if not admission.ok:
                logger.info("exclusive TTS %s load deferred: %s", spec.key, admission.message(spec.key))
                with self._cond:
                    self._stats_for_locked(spec.engine).last_error = admission.message(spec.key)
                    self._loading = False
                    self._loading_engine = None
                    self._loading_model_key = None
                    self._loading_exclusive = False
                    self._update_metrics_locked()
                    self._cond.notify_all()
                    self._cond.wait(timeout=min(_ADMIT_RETRY_SEC, max(0.05, job.deadline - time.monotonic())))
                continue

            proc: _SidecarProc | None = None
            try:
                proc = self._spawn_and_wait_ready(
                    settings, spec, runtime, admission=admission, deadline=job.deadline
                )
            finally:
                with self._cond:
                    self._loading = False
                    self._loading_engine = None
                    self._loading_model_key = None
                    self._loading_exclusive = False
                    self._update_metrics_locked()
                    self._cond.notify_all()

            if proc is None:
                # Preempted during load -- loop back while staying at head of queue.
                with self._cond:
                    self._cond.wait(timeout=min(_ADMIT_RETRY_SEC, max(0.05, job.deadline - time.monotonic())))
                continue

            with self._cond:
                if self._proc is proc and self._alive_locked() and bool(self._queue) and self._queue[0] is job:
                    self._queue.popleft()
                    self._running[job.id] = job
                    self._cancel_idle_locked()
                    self._idle_since = None
                    self._update_metrics_locked()
                    self._cond.notify_all()
                    return proc, admission

    def _spawn_and_wait_ready(
        self,
        settings: Any,
        spec: TTSModelSpec,
        runtime: tuple[str, str],
        *,
        admission: vram.Admission | None,
        deadline: float,
    ) -> _SidecarProc | None:
        venv_python, server_script = runtime
        workdir = tempfile.mkdtemp(prefix=f"lstt-tts-{spec.engine}-")
        port = _free_port()
        models_dir = getattr(settings, "tts_models_dir", None) or getattr(settings, "models_dir", "/models")
        opts = self._plugin_options(settings, spec)
        cmd = [
            venv_python,
            "-u",
            server_script,
            "--engine",
            spec.engine,
            "--model-key",
            spec.key,
            "--hf-repo",
            spec.hf_repo_id,
            "--secondary-hf-repo",
            spec.secondary_hf_repo_id or "",
            "--port",
            str(port),
            "--models-dir",
            str(models_dir),
            "--device",
            "cuda",
            "--options-json",
            json.dumps(opts),
        ]
        env = os.environ.copy()
        env["HF_HOME"] = _writable_hf_home(settings)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # transformers>=5.x auto-downloads Hub Triton/Liger kernels by default,
        # which invoke Triton's C-compiler JIT (`gcc` is absent in python:3.12-slim).
        env.setdefault("USE_HUB_KERNELS", "0")
        # Forward configured Hugging Face token (e.g. LSTT_DIARIZATION_HF_TOKEN
        # or runtime Settings override) so gated TTS repos such as
        # canopylabs/orpheus-3b-0.1-ft authenticate automatically without
        # requiring a separate HF_TOKEN env var.
        if not env.get("HF_TOKEN"):
            hf_token = (
                env.get("HUGGING_FACE_HUB_TOKEN")
                or getattr(settings, "diarization_hf_token", None)
                or env.get("LSTT_DIARIZATION_HF_TOKEN")
            )
            if hf_token:
                env["HF_TOKEN"] = str(hf_token)

        try:
            log = open(Path(workdir) / "server.log", "wb")  # noqa: SIM115
            try:
                popen = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
            finally:
                log.close()
        except Exception as exc:
            if admission is not None:
                admission.release()
            shutil.rmtree(workdir, ignore_errors=True)
            metrics.tts_sidecar_events_total.labels(engine=spec.engine, event="load_failed").inc()
            raise TTSSidecarUnavailable(f"could not start TTS sidecar for {spec.key}: {exc}") from exc

        need_mb = int(spec.measured_peak_vram_mb or settings.tts_vram_mb)
        proc = _SidecarProc(
            popen=popen,
            port=port,
            engine=spec.engine,
            model_key=spec.key,
            sample_rate=spec.sample_rate,
            exclusive=spec.exclusive_vram,
            vram_mb=need_mb,
            workdir=workdir,
            reservation=admission,
        )
        with self._cond:
            self._proc = proc
            self._update_metrics_locked()

        t0 = time.monotonic()
        ready_timeout = min(
            float(getattr(settings, "tts_sidecar_ready_timeout_sec", 300.0)),
            max(0.0, deadline - t0),
        )
        try:
            ready_doc = self._wait_ready(proc, ready_timeout)
        except _SidecarFailure as exc:
            with self._cond:
                preempted = self._load_preempted
                old = self._detach_if_locked(proc, "load_failed" if not preempted else None)
                self._stats_for_locked(spec.engine).last_error = None if preempted else str(exc)
            tail = _log_tail(proc.workdir)
            if old is not None:
                self._terminate(old)
            if preempted:
                return None
            logger.error("TTS sidecar %s failed to load: %s\n%s", spec.key, exc, tail)
            if time.monotonic() >= deadline:
                raise TTSSidecarTimeout(f"TTS sidecar {spec.key} did not become ready before deadline: {exc}") from exc
            raise TTSSidecarRetryable(f"TTS sidecar {spec.key} failed to load: {exc}") from exc

        if isinstance(ready_doc.get("sample_rate"), int) and ready_doc["sample_rate"] > 0:
            proc.sample_rate = ready_doc["sample_rate"]
        reported_vram = ready_doc.get("vram_mb")
        with self._cond:
            st = self._stats_for_locked(spec.engine)
            st.loads_total += 1
            st.last_error = None
            if isinstance(reported_vram, (int, float)) and reported_vram > 0:
                st.vram_mb = int(reported_vram)
            else:
                st.vram_mb = proc.vram_mb
            self._update_metrics_locked()
        metrics.tts_sidecar_events_total.labels(engine=spec.engine, event="load").inc()
        logger.info(
            "TTS sidecar ready: model=%s engine=%s pid=%d port=%d in %.1fs",
            spec.key, spec.engine, popen.pid, port, time.monotonic() - t0,
        )
        return proc

    def _wait_ready(self, proc: _SidecarProc, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        url = f"http://127.0.0.1:{proc.port}{READY_PATH}"
        while True:
            with self._cond:
                if self._load_preempted:
                    raise _SidecarFailure("load preempted")
            rc = proc.popen.poll()
            if rc is not None:
                raise _SidecarFailure(f"TTS sidecar exited rc={rc} before ready", crashed=True)
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:  # noqa: S310
                    doc = json.loads(resp.read() or b"{}")
                    if doc.get("ready"):
                        return doc
            except urllib.error.HTTPError as exc:
                if exc.code >= 500 and exc.code != 503:
                    detail = exc.read()[:500].decode("utf-8", "replace")
                    raise _SidecarFailure(f"sidecar load error HTTP {exc.code}: {detail}", crashed=True) from exc
            except (urllib.error.URLError, OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                raise _SidecarFailure(f"TTS sidecar not ready after {timeout:.0f}s", timed_out=True)
            time.sleep(0.15)

    def _post_pcm(
        self,
        job: _TTSJob,
        proc: _SidecarProc,
        *,
        path: str,
        payload: dict[str, Any],
    ) -> tuple[bytes, int, int | None]:
        with self._cond:
            if job.preempted or self._proc is not proc or not self._alive_locked():
                if job.preempted:
                    raise _Preempted()
                raise _SidecarFailure("TTS sidecar is not running", crashed=True)
        remaining = job.deadline - time.monotonic()
        if remaining <= 0:
            raise _SidecarFailure("TTS job deadline reached", timed_out=True)
        req = urllib.request.Request(
            f"http://127.0.0.1:{proc.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=remaining) as resp:  # noqa: S310
                pcm = resp.read()
                sr = int(resp.headers.get("X-Sample-Rate") or proc.sample_rate)
                hdr_vram = resp.headers.get("X-Sidecar-Vram-Mb")
                vram_mb = int(hdr_vram) if hdr_vram and hdr_vram.isdigit() else None
                return pcm, sr, vram_mb
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode("utf-8", "replace")
            if job.preempted:
                raise _Preempted() from exc
            if exc.code == 400:
                raise TTSSidecarBadRequest(detail) from exc
            crashed = self._check_crash(proc)
            raise _SidecarFailure(f"HTTP {exc.code}: {detail}", crashed=crashed) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if job.preempted:
                raise _Preempted() from exc
            timed_out = isinstance(getattr(exc, "reason", exc), (TimeoutError, socket.timeout))
            crashed = self._check_crash(proc)
            raise _SidecarFailure(
                f"{type(exc).__name__}: {exc}",
                crashed=crashed,
                timed_out=timed_out and not crashed,
            ) from exc

    def _check_crash(self, proc: _SidecarProc) -> bool:
        try:
            proc.popen.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            return False
        with self._cond:
            old = self._detach_if_locked(proc, "crash")
            if old is not None:
                self._stats_for_locked(proc.engine).crashes_total += 1
        if old is not None:
            logger.error(
                "TTS sidecar %s crashed (rc=%s):\n%s",
                proc.model_key, proc.popen.returncode, _log_tail(proc.workdir),
            )
            self._terminate(old)
        return True

    def _record_timing(self, engine: str, mode: str, wall_s: float, audio_s: float) -> None:
        metrics.tts_synthesis_duration_seconds.labels(engine=engine, mode=mode).observe(max(0.0, wall_s))
        if audio_s > 0:
            metrics.tts_audio_seconds_total.labels(engine=engine, mode=mode).inc(audio_s)
            rtf = wall_s / audio_s
            metrics.tts_rtf.labels(engine=engine, mode=mode).observe(rtf)
            with self._cond:
                self._stats_for_locked(engine).last_rtf = rtf

    # -- process control, idle unload & preemption -------------------------- #

    def _after_job_locked(self, settings: Any) -> None:
        if not self._running and not self._loading and self._alive_locked():
            self._idle_since = time.monotonic()
            timeout = float(getattr(settings, "tts_sidecar_idle_timeout_sec", 300.0))
            self._schedule_idle_locked(timeout)
        self._update_metrics_locked()
        self._cond.notify_all()

    def _detach_locked(self, event: str | None) -> _SidecarProc | None:
        old, self._proc = self._proc, None
        self._cancel_idle_locked()
        self._idle_since = None
        if old is not None and event:
            metrics.tts_sidecar_events_total.labels(engine=old.engine, event=event).inc()
        self._update_metrics_locked()
        return old

    def _detach_if_locked(self, proc: _SidecarProc, event: str | None) -> _SidecarProc | None:
        if self._proc is proc:
            return self._detach_locked(event)
        return None

    @staticmethod
    def _terminate(proc: _SidecarProc, grace_sec: float = 5.0) -> None:
        """SIGTERM -> SIGKILL the sidecar's process group, release any VRAM
        reservation, and clean up workdir. Never called while holding _cond."""
        p = proc.popen
        try:
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    p.terminate()
                try:
                    p.wait(timeout=grace_sec)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        p.kill()
                    p.wait(timeout=5.0)
        except Exception:  # noqa: BLE001
            logger.exception("error stopping TTS sidecar pid=%s (%s)", p.pid, proc.model_key)
        finally:
            if proc.reservation is not None:
                proc.reservation.release()
                proc.reservation = None
            shutil.rmtree(proc.workdir, ignore_errors=True)

    def _cancel_idle_locked(self) -> None:
        self._idle_token += 1
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_locked(self, timeout: float) -> None:
        self._cancel_idle_locked()
        token = self._idle_token
        if timeout <= 0:
            if not self._queue:
                old = self._detach_locked("unload_idle")
                if old is not None:
                    threading.Thread(target=self._terminate, args=(old,), daemon=True).start()
            return
        self._idle_timer = threading.Timer(timeout, self._on_idle, args=(token,))
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _on_idle(self, token: int) -> None:
        with self._cond:
            if token != self._idle_token or self._running or self._loading or not self._alive_locked():
                return
            logger.info("TTS sidecar %s idle: unloading", self._proc.model_key if self._proc else "?")
            old = self._detach_locked("unload_idle")
        if old is not None:
            self._terminate(old)

    def stop_if_idle(self) -> bool:
        """Evict an idle GPU TTS sidecar so another GPU workload can have the card.
        Never blocks and never touches a busy sidecar (``vram.reclaim_idle_workers``)."""
        if not self._cond.acquire(blocking=False):
            return False
        try:
            if self._running or self._loading or not self._alive_locked():
                return False
            logger.info(
                "evicting idle TTS sidecar (%s, pid=%s) to free VRAM",
                self._proc.model_key if self._proc else "?",
                self._proc.popen.pid if self._proc else "?",
            )
            old = self._detach_locked("evicted")
        finally:
            self._cond.release()
        if old is not None:
            self._terminate(old)
            return True
        return False

    def preempt_for_live_call(self, settings: Any) -> bool:
        """Preempt a busy/loading exclusive-VRAM TTS sidecar for an incoming
        live gRPC ASR call (LS-19 / LS-21). Caller MUST invoke
        ``resume_after_preempt()`` once re-checking admission."""
        with self._cond:
            if not self.is_exclusive_active():
                return False
            self._suspended += 1
            for j in self._running.values():
                if j.exclusive:
                    j.preempted = True
            if self._loading and self._loading_exclusive:
                self._load_preempted = True
            old = self._detach_locked("preempted")
            need = old.vram_mb if old is not None else 0
            eng = (old.engine if old is not None else self._loading_engine) or "moss_ttsd"
            self._stats_for_locked(eng).preemptions_total += 1
        metrics.tts_preemptions_total.labels(engine=eng).inc()
        try:
            free_before = gpu.free_vram_mb() if need else None
            if old is not None:
                logger.warning(
                    "preempting exclusive TTS sidecar %s (pid=%d) for a live gRPC call",
                    old.model_key, old.popen.pid,
                )
                self._terminate(old, grace_sec=PREEMPT_TERM_GRACE_SEC)
            if free_before is not None and need:
                wait_sec = float(getattr(settings, "tts_preempt_wait_sec", 5.0))
                deadline = time.monotonic() + wait_sec
                while time.monotonic() < deadline:
                    free = gpu.free_vram_mb()
                    if free is None or free >= free_before + need // 2:
                        break
                    time.sleep(0.1)
        except BaseException:
            self.resume_after_preempt()
            raise
        return True

    def resume_after_preempt(self) -> None:
        with self._cond:
            self._suspended = max(0, self._suspended - 1)
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            old = self._detach_locked(None)
        if old is not None:
            self._terminate(old)

    def reset_for_tests(self) -> None:
        """Stop any running sidecar and clear in-memory stats/queue state for test isolation."""
        with self._cond:
            old = self._detach_locked(None)
            self._loading = False
            self._loading_engine = None
            self._loading_model_key = None
            self._loading_exclusive = False
            self._load_preempted = False
            self._running.clear()
            self._queue.clear()
            self._suspended = 0
            self._idle_since = None
            self._stats = {
                eng: _EngineStats() for eng in sorted(tts_models.GPU_SIDECAR_ENGINES)
            }
            self._update_metrics_locked()
            self._cond.notify_all()
        if old is not None:
            self._terminate(old)


_MANAGER = TTSSidecarManager()


def get_manager() -> TTSSidecarManager:
    return _MANAGER


def stop_tts_sidecars() -> None:
    _MANAGER.stop()


def preempt_and_admit(settings: Any, admit: Callable[[], vram.Admission]) -> vram.Admission | None:
    """For a live gRPC ASR call whose VRAM admission just failed: preempt a
    running exclusive-VRAM TTS sidecar (moss-ttsd-8b / vibevoice-7b) and re-run
    ``admit``. Returns the new admission, or None when nothing exclusive was
    running. Blocking -- invoke via ``asyncio.to_thread`` from the gRPC loop."""
    mgr = get_manager()
    if not mgr.is_exclusive_active():
        return None
    if not mgr.preempt_for_live_call(settings):
        return None
    try:
        return admit()
    finally:
        mgr.resume_after_preempt()


atexit.register(stop_tts_sidecars)
