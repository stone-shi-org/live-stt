"""End-to-end lifecycle, VRAM admission, idle unload, burst-503, FIFO queue,
crash recovery, and live-call preemption tests for ``live_stt/tts_sidecar.py``
(LS-21).

Drives ``tests/fakes/fake_tts_sidecar.py`` as a real subprocess over loopback
HTTP (mirroring ``tests/test_nemotron.py``), with zero GPU and zero model
weights.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from live_stt import db, gpu, tts_models, tts_sidecar, vram
from live_stt.backends import installer
from live_stt.config import Settings

FAKE_SIDECAR = str(Path(__file__).resolve().parent / "fakes" / "fake_tts_sidecar.py")


def _seed_active_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engines: tuple[str, ...] = ("orpheus", "qwen3_tts", "dia", "moss_ttsd", "vibevoice"),
    *,
    free_vram_mb: int = 24000,
    total_vram_mb: int = 24576,
    idle_timeout_sec: float = 30.0,
    job_timeout_sec: float = 15.0,
) -> tuple[Settings, Path]:
    db_path = tmp_path / "live_stt.db"
    conn = db.connect(str(db_path))
    installer.ensure_schema(conn)
    for eng in engines:
        inst_dir = tmp_path / "backends" / eng / "cuda" / "v1-cu126"
        venv_bin = inst_dir / "venv" / "bin"
        venv_bin.mkdir(parents=True, exist_ok=True)
        py_link = venv_bin / "python"
        if not py_link.exists():
            os.symlink(sys.executable, py_link)
        conn.execute(
            "INSERT OR REPLACE INTO installed_backends VALUES (?,?,?,?,?,?,1)",
            (eng, "cuda", "v1-cu126", "sha", str(inst_dir), "2026-01-01T00:00:00+00:00"),
        )
    conn.commit()
    conn.close()

    log_path = tmp_path / "sidecar.jsonl"
    monkeypatch.setenv("FAKE_TTS_LOG", str(log_path))
    monkeypatch.setenv("FAKE_TTS_READY_DELAY", "0.02")
    monkeypatch.setenv("FAKE_TTS_SYNTH_DELAY", "0.0")
    monkeypatch.setenv("FAKE_TTS_AUDIO_MS", "250")
    monkeypatch.setenv("FAKE_TTS_VRAM_MB", "7400")
    monkeypatch.setattr(tts_sidecar, "_sidecar_server_script", lambda: FAKE_SIDECAR)
    monkeypatch.setattr(vram, "_total_mb_cache", None)
    monkeypatch.setattr(gpu, "device_name", lambda: "NVIDIA GeForce RTX 3090")
    monkeypatch.setattr(gpu, "total_vram_mb", lambda: total_vram_mb)
    monkeypatch.setattr(gpu, "free_vram_mb", lambda: free_vram_mb)
    monkeypatch.setattr(gpu, "compute_cap", lambda: 8.6)

    settings = Settings(
        _env_file=None,
        db_path=str(db_path),
        backends_dir=str(tmp_path / "backends"),
        models_dir=str(tmp_path / "models"),
        tts_sidecar_idle_timeout_sec=idle_timeout_sec,
        tts_sidecar_ready_timeout_sec=10.0,
        tts_exclusive_job_timeout_sec=job_timeout_sec,
        tts_preempt_wait_sec=2.0,
    )
    return settings, log_path


def _read_events(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]


def test_lazy_load_warm_reuse_streaming_and_model_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, log_path = _seed_active_engines(tmp_path, monkeypatch)
    mgr = tts_sidecar.get_manager()

    # Initially unloaded
    snap0 = mgr.snapshot()
    assert snap0["orpheus"]["state"] == "unloaded"
    assert snap0["orpheus"]["loads_total"] == 0

    # First call lazy-loads orpheus
    orpheus_spec = tts_models.resolve("orpheus-3b")
    pcm1, sr1 = mgr.synthesize_single(settings, orpheus_spec, text="Hello <laugh>!", voice="tara")
    assert sr1 == 24000 and len(pcm1) > 0
    snap1 = mgr.snapshot()
    assert snap1["orpheus"]["state"] == "ready"
    assert snap1["orpheus"]["loads_total"] == 1
    assert snap1["orpheus"]["vram_mb"] == 7400
    pid1 = snap1["orpheus"]["pid"]
    assert pid1 is not None

    # Second call reuses the exact same warm PID (no reload)
    pcm2, sr2 = mgr.synthesize_single(settings, orpheus_spec, text="Second line.", voice="leo")
    assert sr2 == 24000 and len(pcm2) > 0
    snap2 = mgr.snapshot()
    assert snap2["orpheus"]["pid"] == pid1
    assert snap2["orpheus"]["loads_total"] == 1

    # Streaming call also reuses the warm PID and yields 16-bit aligned PCM chunks
    chunks = list(mgr.synthesize_single_stream(settings, orpheus_spec, text="Stream me.", voice="tara"))
    assert len(chunks) >= 1
    assert sum(len(c) for c, _ in chunks) > 0
    assert all(sr == 24000 and len(c) % 2 == 0 for c, sr in chunks)
    assert mgr.snapshot()["orpheus"]["pid"] == pid1

    # Switching to qwen3-tts-1.7b terminates orpheus and loads qwen3_tts
    qwen_spec = tts_models.resolve("qwen3-tts-1.7b")
    pcm3, sr3 = mgr.synthesize_single(
        settings, qwen_spec, text="Switching model.", voice="Ryan", instructions="Cheerful"
    )
    assert sr3 == 24000 and len(pcm3) > 0
    snap3 = mgr.snapshot()
    assert snap3["orpheus"]["state"] == "unloaded"
    assert snap3["qwen3_tts"]["state"] == "ready"
    assert snap3["qwen3_tts"]["pid"] != pid1
    assert len(mgr.warmed_snapshot()) == 1
    assert mgr.warmed_snapshot()[0]["model"] == "qwen3-tts-1.7b"

    # on_backend_activated evicts the matching idle sidecar
    assert mgr.on_backend_activated("qwen3_tts", "cuda") is True
    assert mgr.snapshot()["qwen3_tts"]["state"] == "unloaded"

    events = _read_events(log_path)
    assert sum(1 for e in events if e["event"] == "start") == 2


def test_idle_unload_and_vram_reclaim_idle_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Idle timer unloads warm sidecar automatically
    settings, _ = _seed_active_engines(tmp_path, monkeypatch, idle_timeout_sec=0.25)
    mgr = tts_sidecar.get_manager()
    spec = tts_models.resolve("dia-1.6b")

    pcm, sr = mgr.synthesize_dialogue(
        settings,
        spec,
        speakers=[{"id": "A", "voice": "S1"}, {"id": "B", "voice": "S2"}],
        turns=[{"speaker": "A", "text": "Hi"}, {"speaker": "B", "text": "Hello"}],
    )
    assert sr == 44100 and len(pcm) > 0
    assert mgr.snapshot()["dia"]["state"] == "ready"

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and mgr.snapshot()["dia"]["state"] != "unloaded":
        time.sleep(0.05)
    assert mgr.snapshot()["dia"]["state"] == "unloaded"
    assert mgr.snapshot()["dia"]["vram_mb"] == 0

    # 2. vram.reclaim_idle_workers() evicts an idle GPU TTS sidecar immediately
    settings2 = settings.model_copy(update={"tts_sidecar_idle_timeout_sec": 60.0})
    mgr.synthesize_dialogue(
        settings2,
        spec,
        speakers=[{"id": "A", "voice": "S1"}],
        turns=[{"speaker": "A", "text": "Warm again"}],
    )
    assert mgr.snapshot()["dia"]["state"] == "ready"
    # Idle sidecar MUST NOT hold a VRAM reservation (so other GPU work is not blocked)
    assert vram.has_other_gpu_work() is False
    assert vram.reclaim_idle_workers() >= 1
    assert mgr.snapshot()["dia"]["state"] == "unloaded"


def test_non_exclusive_vram_burst_fails_fast_with_vram_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only 2000 MiB free on a 24 GB card -> orpheus-3b (9500 MiB) must fail fast with TTSSidecarVramBusy
    settings, log_path = _seed_active_engines(tmp_path, monkeypatch, free_vram_mb=2000)
    mgr = tts_sidecar.get_manager()
    spec = tts_models.resolve("orpheus-3b")

    with pytest.raises(tts_sidecar.TTSSidecarVramBusy) as exc_info:
        mgr.synthesize_single(settings, spec, text="Burst test.", voice="tara")
    assert exc_info.value.status == 503
    assert exc_info.value.retry_after_sec is not None
    # Process was never even spawned
    assert _read_events(log_path) == []


def test_exclusive_vram_waits_for_other_gpu_work_and_runs_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, _ = _seed_active_engines(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_TTS_SYNTH_DELAY", "0.15")
    mgr = tts_sidecar.get_manager()
    spec = tts_models.resolve("moss-ttsd-8b")

    # Hold an active ASR GPU reservation so exclusive TTS must wait until it finishes
    live_res = vram.admit(settings, model_key="realtime_eou_120m-v1", model_mb=260, fallback_mb=260)
    assert live_res.ok and vram.has_other_gpu_work() is True

    completion_order: list[str] = []
    errors: list[BaseException] = []

    def run_job(label: str) -> None:
        try:
            pcm, sr = mgr.synthesize_dialogue(
                settings,
                spec,
                speakers=[{"id": "A", "voice": "S1"}],
                turns=[{"speaker": "A", "text": f"Job {label}"}],
            )
            assert sr == 24000 and len(pcm) > 0
            completion_order.append(label)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_job, args=("first",))
    t1.start()
    # Wait until first job is queued waiting on live_res
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and mgr.aggregate_queue_depth() < 1:
        time.sleep(0.02)
    assert mgr.aggregate_queue_depth() == 1

    t2 = threading.Thread(target=run_job, args=("second",))
    t2.start()
    while time.monotonic() < deadline and mgr.aggregate_queue_depth() < 2:
        time.sleep(0.02)
    assert mgr.aggregate_queue_depth() == 2

    # Release the live call reservation -> queued exclusive jobs drain in strict FIFO order
    live_res.release()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not errors
    assert completion_order == ["first", "second"]


def test_live_call_preempts_stubborn_exclusive_tts_sidecar_under_3s_and_requeues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LS-21 critical acceptance test: a busy exclusive-VRAM TTS sidecar
    (moss-ttsd-8b) that ignores SIGTERM during synthesis is killed via
    PREEMPT_TERM_GRACE_SEC -> SIGKILL in < 3 s when a live gRPC ASR call
    needs VRAM, the live call is admitted, and the interrupted dialogue job
    re-queues at the head and finishes once the live call completes."""
    settings, log_path = _seed_active_engines(tmp_path, monkeypatch, job_timeout_sec=15.0)
    monkeypatch.setenv("FAKE_TTS_SYNTH_DELAY", "1.2")
    monkeypatch.setenv("FAKE_TTS_STUBBORN_SIGTERM", "1")
    monkeypatch.setenv("FAKE_TTS_VRAM_MB", "21000")

    # Simulate nvidia-smi free VRAM dropping to 200 MiB once moss_ttsd's
    # subprocess has actually spawned (pid != None), and recovering to
    # 24000 MiB as soon as moss_ttsd is killed.
    mgr = tts_sidecar.get_manager()

    def dynamic_free_vram() -> int:
        snap = mgr.snapshot()["moss_ttsd"]
        if snap["pid"] is not None:
            return 200
        return 24000

    monkeypatch.setattr(gpu, "free_vram_mb", dynamic_free_vram)

    spec = tts_models.resolve("moss-ttsd-8b")
    dialogue_result: dict[str, object] = {}

    def run_dialogue() -> None:
        try:
            pcm, sr = mgr.synthesize_dialogue(
                settings,
                spec,
                speakers=[{"id": "A", "voice": "S1"}, {"id": "B", "voice": "S2"}],
                turns=[{"speaker": "A", "text": "Long turn"}, {"speaker": "B", "text": "Reply"}],
            )
            dialogue_result["pcm"] = pcm
            dialogue_result["sr"] = sr
        except BaseException as exc:
            dialogue_result["error"] = exc

    th = threading.Thread(target=run_dialogue)
    th.start()

    # Wait until the exclusive TTS sidecar is actively busy on synthesis
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and mgr.snapshot()["moss_ttsd"]["state"] != "busy":
        time.sleep(0.02)
    assert mgr.snapshot()["moss_ttsd"]["state"] == "busy"
    assert mgr.is_exclusive_active() is True
    first_pid = mgr.snapshot()["moss_ttsd"]["pid"]

    # Incoming live gRPC ASR call fails initial VRAM admission (only 200 MiB free),
    # then calls tts_sidecar.preempt_and_admit() -- must complete in < 3.0s!
    def admit_live_call() -> vram.Admission:
        return vram.admit(settings, model_key="realtime_eou_120m-v1", model_mb=260, fallback_mb=260)

    initial_admit = admit_live_call()
    assert initial_admit.ok is False

    # Shorten subsequent synth delay so the requeued retry finishes swiftly after the live call ends
    monkeypatch.setenv("FAKE_TTS_SYNTH_DELAY", "0.05")
    t0 = time.monotonic()
    admitted = tts_sidecar.preempt_and_admit(settings, admit_live_call)
    preempt_elapsed = time.monotonic() - t0

    assert admitted is not None and admitted.ok is True
    assert preempt_elapsed < 3.0, f"preemption took {preempt_elapsed:.2f}s (must be < 3s)"

    # Live call holds GPU briefly, then finishes and releases VRAM reservation
    time.sleep(0.15)
    admitted.release()

    # Interrupted dialogue job must re-queue, respawn a fresh sidecar PID, and succeed
    th.join(timeout=10.0)
    assert not th.is_alive(), "re-queued dialogue job did not complete"
    assert "error" not in dialogue_result, dialogue_result.get("error")
    assert dialogue_result.get("sr") == 24000
    assert len(dialogue_result.get("pcm", b"")) > 0  # type: ignore[arg-type]

    snap = mgr.snapshot()["moss_ttsd"]
    assert snap["preemptions_total"] == 1
    assert snap["requeues_total"] == 1
    assert snap["pid"] != first_pid

    # Confirm the stubborn sidecar really deferred SIGTERM (so SIGKILL escalation fired)
    events = _read_events(log_path)
    assert any(e["event"] == "term_deferred" for e in events)


def test_exclusive_vram_deadline_timeout_returns_retryable_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, _ = _seed_active_engines(tmp_path, monkeypatch, job_timeout_sec=0.35)
    mgr = tts_sidecar.get_manager()
    spec = tts_models.resolve("vibevoice-7b")

    # Hold another GPU reservation longer than the job timeout
    blocker = vram.admit(settings, model_key="realtime_eou_120m-v1", model_mb=260, fallback_mb=260)
    try:
        with pytest.raises(tts_sidecar.TTSSidecarTimeout) as exc_info:
            mgr.synthesize_dialogue(
                settings,
                spec,
                speakers=[{"id": "A", "voice": "S1"}],
                turns=[{"speaker": "A", "text": "Timeout me"}],
            )
        assert exc_info.value.status == 503
        assert exc_info.value.retry_after_sec is not None
        assert mgr.snapshot()["vibevoice"]["timeouts_total"] == 1
    finally:
        blocker.release()


def test_crash_recovery_returns_retryable_and_reloads_on_next_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, _ = _seed_active_engines(tmp_path, monkeypatch)
    crash_marker = tmp_path / "crashed_once"
    monkeypatch.setenv("FAKE_TTS_CRASH_ONCE_FILE", str(crash_marker))

    mgr = tts_sidecar.get_manager()
    spec = tts_models.resolve("orpheus-3b")

    # First request crashes the sidecar mid-synth -> TTSSidecarRetryable (503 + Retry-After)
    with pytest.raises(tts_sidecar.TTSSidecarRetryable) as exc_info:
        mgr.synthesize_single(settings, spec, text="Crash first", voice="tara")
    assert exc_info.value.status == 503
    assert exc_info.value.retry_after_sec is not None
    assert mgr.snapshot()["orpheus"]["crashes_total"] == 1
    assert mgr.snapshot()["orpheus"]["state"] == "unloaded"

    # Second request spawns a clean sidecar and succeeds
    pcm, sr = mgr.synthesize_single(settings, spec, text="Recover cleanly", voice="tara")
    assert sr == 24000 and len(pcm) > 0
    assert mgr.snapshot()["orpheus"]["state"] == "ready"
    assert mgr.snapshot()["orpheus"]["loads_total"] == 2


def test_sidecar_forwards_diarization_hf_token_as_hf_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gated TTS repos (e.g. canopylabs/orpheus-3b-0.1-ft) need HF_TOKEN in the
    sidecar subprocess environment; forward settings.diarization_hf_token when
    HF_TOKEN is not explicitly set."""
    settings, _ = _seed_active_engines(tmp_path, monkeypatch)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("LSTT_DIARIZATION_HF_TOKEN", raising=False)
    settings = settings.model_copy(update={"diarization_hf_token": "hf_test_token_value"})

    captured_env: dict[str, str] = {}
    real_popen = tts_sidecar.subprocess.Popen

    def spy_popen(*args, **kwargs):
        captured_env.update(kwargs.get("env") or {})
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(tts_sidecar.subprocess, "Popen", spy_popen)

    mgr = tts_sidecar.get_manager()
    spec = tts_models.resolve("orpheus-3b")
    pcm, sr = mgr.synthesize_single(settings, spec, text="Token check", voice="tara")
    assert sr == 24000 and len(pcm) > 0
    assert captured_env.get("HF_TOKEN") == "hf_test_token_value"
    assert captured_env.get("USE_HUB_KERNELS") == "0"


def test_concurrent_retries_for_same_non_exclusive_model_do_not_double_reserve_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: 3 concurrent requests for orpheus-3b (9500 MiB each) on a 24 GB
    card during a slow cold load previously stacked 3x9500=28500 MiB of in-flight
    VRAM reservations for ONE shared sidecar process and failed the 3rd with
    'insufficient VRAM: 5126MB free, 11957MB required'."""
    settings, log_path = _seed_active_engines(tmp_path, monkeypatch, free_vram_mb=24126)
    monkeypatch.setenv("FAKE_TTS_LOAD_DELAY", "0.25")
    monkeypatch.setenv("FAKE_TTS_SYNTH_DELAY", "0.1")

    mgr = tts_sidecar.get_manager()
    spec = tts_models.resolve("orpheus-3b")

    results: list[tuple[int, int]] = []
    errors: list[BaseException] = []

    def worker(idx: int) -> None:
        try:
            pcm, sr = mgr.synthesize_single(settings, spec, text=f"Retry {idx}", voice="tara")
            results.append((len(pcm), sr))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
        time.sleep(0.03)
    for t in threads:
        t.join(timeout=15.0)

    assert not errors, errors
    assert len(results) == 3
    assert all(n > 0 and sr == 24000 for n, sr in results)
    # Exactly ONE sidecar process was spawned and reused across all 3 requests
    events = _read_events(log_path)
    assert sum(1 for e in events if e["event"] == "start") == 1
