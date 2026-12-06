from __future__ import annotations

import urllib.error
import urllib.request

import pytest
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families

from live_stt import diarization_models, metrics, models, tts_models
from live_stt.admin_http import serve_admin_http
from live_stt.admission import WorkerBudget
from live_stt.config import Settings
from live_stt.state import ServerState

EXPECTED_METRICS = {
    "live_stt_build_info",
    "live_stt_streams_active",
    "live_stt_streams_total",
    "live_stt_stream_duration_seconds",
    "live_stt_audio_seconds_total",
    "live_stt_feed_duration_seconds",
    "live_stt_model_load_duration_seconds",
    "live_stt_worker_restarts_total",
    "live_stt_rotations_total",
    "live_stt_stream_init_failures_total",
    "live_stt_asr_errors_total",
    "live_stt_admission_rejections_total",
    "live_stt_words_total",
    "live_stt_transcript_chars_total",
    "live_stt_gpu_free_vram_mb",
    "live_stt_diarization_sessions_active",
    "live_stt_diarization_requests_total",
    "live_stt_transcribe_sessions_active",
    "live_stt_transcribe_requests_total",
    "live_stt_tts_sessions_active",
    "live_stt_tts_requests_total",
    "live_stt_tts_chars_total",
    "live_stt_tts_sidecar_state",
    "live_stt_tts_sidecar_vram_mb",
    "live_stt_tts_queue_depth",
    "live_stt_tts_preemptions_total",
    "live_stt_tts_requeues_total",
    "live_stt_tts_sidecar_events_total",
    "live_stt_tts_synthesis_duration_seconds",
    "live_stt_tts_audio_seconds_total",
    "live_stt_tts_rtf",
}


def _dump() -> str:
    from prometheus_client import generate_latest

    return generate_latest(REGISTRY).decode()


def test_all_expected_metrics_are_registered() -> None:
    families = list(text_string_to_metric_families(_dump()))
    names = set()
    for fam in families:
        names.add(fam.name)
        # Counters render as e.g. "live_stt_words_total" with the family name
        # already stripped of the _total suffix by the parser for some
        # client versions -- cover both forms defensively.
        names.add(fam.name + "_total")
    missing = EXPECTED_METRICS - names
    assert not missing, f"missing metrics: {missing}"


def test_metrics_output_parses_as_valid_prometheus_text() -> None:
    # If this doesn't raise, the exposition format is well-formed.
    list(text_string_to_metric_families(_dump()))


def test_no_metric_carries_a_stream_identifying_label() -> None:
    forbidden = {"stream_id", "call_id", "call_ref"}
    for metric in REGISTRY.collect():
        for sample in metric.samples:
            assert not (forbidden & sample.labels.keys()), (
                f"metric {sample.name} has a forbidden label: {sample.labels.keys()}"
            )


def test_set_build_info_sets_expected_labels() -> None:
    metrics.set_build_info(
        version="abc1234",
        parakeet_ref="deadbeef",
        backend="cpu",
        model="realtime_eou_120m-v1",
        n_threads=2,
        ggml_features="AVX2 FMA F16C",
    )
    dump = _dump()
    assert 'version="abc1234"' in dump
    assert 'model="realtime_eou_120m-v1"' in dump
    assert 'n_threads="2"' in dump


def test_stream_duration_buckets_cover_a_two_hour_call() -> None:
    # The default prometheus_client buckets top out at 10s -- useless for a
    # 30-120 minute call. Confirm the custom buckets actually go that high.
    assert max(metrics.STREAM_DURATION_BUCKETS) >= 7200


def test_feed_duration_has_a_bucket_edge_at_the_realtime_budget() -> None:
    # 320ms is nemotron's per-chunk realtime budget -- a deliberate bucket
    # edge, not an arbitrary histogram shape.
    assert 0.32 in metrics.FEED_DURATION_BUCKETS


@pytest.mark.asyncio
async def test_metrics_http_endpoint_serves_valid_output() -> None:
    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode()
        list(text_string_to_metric_families(body))  # parses without raising
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_health_endpoint_is_200_at_capacity_and_503_while_draining() -> None:
    settings = Settings(_env_file=None, max_concurrent_calls=1)
    budget = WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots)
    state = ServerState(settings=settings, budget=budget)
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]

        budget.try_admit_call()  # now "at capacity" (1/1) -- still healthy
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert resp.status == 200

        state.draining = True
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5)
            assert False, "expected HTTPError for 503"
        except urllib.error.HTTPError as exc:
            assert exc.code == 503
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_stats_web_page_endpoint() -> None:
    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        for path in ("/", "/stats", "/dashboard"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                assert resp.status == 200
                assert "text/html" in resp.headers.get("Content-Type", "")
                html_body = resp.read().decode()
                assert "Live-STT Streaming ASR" in html_body
                assert "Admin & Real-time Stats Dashboard" in html_body
                # GPU/VRAM and diarization-session cards (see admin_http.py).
                assert 'id="valGpuVramFree"' in html_body
                assert 'id="valGpuUtil"' in html_body
                assert 'id="valDiarizeActive"' in html_body
                assert 'id="valDiarizeTotals"' in html_body
                assert 'id="vramProgressBar"' in html_body
                # Diarization model row (in addition to the pre-existing
                # default_model/ASR row) -- CLAUDE.md's requested addition.
                assert 'id="cfgDiarizationModel"' in html_body
                # Live "what's running right now" table for diarization.
                assert 'id="diarizeActiveTbody"' in html_body
                # Batch transcript (POST /v1/audio/transcriptions) cards +
                # live table -- the direct analogue of the diarization ones.
                assert 'id="valTranscribeActive"' in html_body
                assert 'id="valTranscribeTotals"' in html_body
                assert 'id="transcribeActiveTbody"' in html_body
                # TTS (POST /v1/audio/speech + /v1/audio/speech/dialogue) cards + live table + config row
                assert 'id="valTtsActive"' in html_body
                assert 'id="valTtsTotals"' in html_body
                assert 'id="ttsActiveTbody"' in html_body
                assert 'id="ttsSidecarsTbody"' in html_body
                assert 'id="ttsRecentTbody"' in html_body
                assert 'id="ttsVoicesBody"' in html_body
                assert "/v1/audio/speech/dialogue" in html_body
                assert 'id="cfgTtsModel"' in html_body
                # Supported Models by Service section (Live Call / Batch
                # Transcript / Diarization / TTS), driven by /v1/models.
                assert 'id="svcLiveCallTbody"' in html_body
                assert 'id="svcTranscriptTbody"' in html_body
                assert 'id="svcDiarizationTbody"' in html_body
                assert 'id="svcTTSTbody"' in html_body
                # Warmed / Standby Workers table and KPI pill (LS-12)
                assert 'id="warmedWorkersTbody"' in html_body
                assert 'id="valWarmedWorkersTotal"' in html_body
                assert 'id="valWarmedWorkersCount"' in html_body
                # Copy-to-clipboard buttons next to model names -- the
                # helper function, the CSS class, and the two static
                # default_model/diarization_model config rows all get one;
                # the Supported Models table rows and the Active Transcript
                # Requests row get theirs via the copyBtn() JS helper at
                # render time (not visible as static markup here).
                assert 'function copyToClipboard(' in html_body
                assert 'class="copy-btn"' in html_body
                assert 'function copyBtn(' in html_body
                # LS-6: Compact charts and visual metrics
                assert 'class="kpi-strip"' in html_body
                assert 'id="gaugeCircleCalls"' in html_body
                assert 'id="gaugeCircleWorkers"' in html_body
                assert 'id="gaugeCircleVram"' in html_body
                assert 'id="activitySparkline"' in html_body
                assert 'id="diarSegOk"' in html_body
                assert 'id="xscribeSegOk"' in html_body
                assert 'id="ttsSegOk"' in html_body
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_config_http_endpoint() -> None:
    import json

    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/config", timeout=5) as resp:
            assert resp.status == 200
            doc = json.loads(resp.read().decode())
            assert "grpc_port" in doc
            # LS-5: the single global "backend" field was replaced by
            # independent per-engine fields (parakeet_backend/
            # whisper_backend/parakeet_tdt_backend) -- see live_stt/config.py.
            assert "parakeet_backend" in doc
            assert "whisper_backend" in doc
            assert "parakeet_tdt_backend" in doc
            assert "max_concurrent_calls" in doc
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_stats_json_endpoint_includes_gpu_and_diarization() -> None:
    import json

    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            assert resp.status == 200
            doc = json.loads(resp.read().decode())

        # Pre-existing fields still present.
        assert "active_calls" in doc
        assert "max_concurrent_calls" in doc

        # This dev host has no nvidia-smi -- all four gpu fields None
        # together (never a mix of some real, some None; see gpu.py).
        assert doc["gpu"] == {
            "free_vram_mb": None,
            "total_vram_mb": None,
            "used_vram_mb": None,
            "utilization_pct": None,
            # card-relative reserve (live_stt/vram.py); no card => the absolute floor
            "reserve_mb": settings.vram_reserve_mb,
        }
        # Fresh ServerState -- diarization_sessions starts at all zeros,
        # with no in-flight requests in the live list.
        assert doc["diarization"] == {
            "active": 0,
            "completed_total": 0,
            "failed_total": 0,
            "rejected_vram_total": 0,
            "active_requests": [],
        }
        # transcribe_sessions (live_stt/transcribe_sessions.py) -- same
        # fresh-zero-state shape, plus rejected_capacity_total (this path
        # has a WorkerBudget capacity gate diarization doesn't).
        assert doc["transcribe"] == {
            "active": 0,
            "completed_total": 0,
            "failed_total": 0,
            "rejected_vram_total": 0,
            "rejected_capacity_total": 0,
            "active_requests": [],
        }
        # tts_sessions + LS-21 GPU sidecars (live_stt/tts_sessions.py + tts_sidecar.py)
        assert doc["tts"]["active"] == 0
        assert doc["tts"]["completed_total"] == 0
        assert doc["tts"]["failed_total"] == 0
        assert doc["tts"]["rejected_vram_total"] == 0
        assert doc["tts"]["rejected_capacity_total"] == 0
        assert doc["tts"]["active_requests"] == []
        assert doc["tts"]["warm_worker"] is None
        assert doc["tts"]["queue_depth"] == 0
        assert doc["tts"]["preemptions_total"] == 0
        assert doc["tts"]["recent_requests"] == []
        assert set(doc["tts"]["sidecars"]) == {
            "orpheus",
            "qwen3_tts",
            "chatterbox",
            "dia",
            "moss_ttsd",
            "vibevoice",
        }
        assert all(s["state"] == "unloaded" for s in doc["tts"]["sidecars"].values())
        # Warmed / standby workers (LS-12)
        assert doc["stt_worker_pool"] == {
            "standby_workers": [],
            "standby_count": 0,
        }
        assert doc["warmed_workers"] == []
        assert doc["gpu_capacity"] is None
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_health_and_stats_gpu_capacity_on_gpu_vs_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from live_stt import gpu, vram

    monkeypatch.setattr(vram, "_total_mb_cache", None)
    monkeypatch.setattr(gpu, "total_vram_mb", lambda: 4096)
    monkeypatch.setattr(gpu, "free_vram_mb", lambda: 4000)
    monkeypatch.setattr(gpu, "used_vram_mb", lambda: 96)
    monkeypatch.setattr(gpu, "utilization_pct", lambda: 0)

    # 1. CPU backends: gpu_capacity is None, health capacity omits effective_total.
    cpu_settings = Settings(
        _env_file=None,
        parakeet_backend="cpu",
        whisper_backend="cpu",
        parakeet_tdt_backend="cpu",
        max_concurrent_calls=20,
    )
    cpu_state = ServerState(
        settings=cpu_settings,
        budget=WorkerBudget(cpu_settings.max_concurrent_calls, cpu_settings.reserve_slots),
    )
    server = serve_admin_http("127.0.0.1", 0, cpu_state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            health_doc = json.loads(resp.read().decode())
        assert health_doc["capacity"] == {"used": 0, "total": 20, "admitting": True}
        assert "effective_total" not in health_doc["capacity"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            stats_doc = json.loads(resp.read().decode())
        assert stats_doc["gpu_capacity"] is None
    finally:
        server.shutdown()

    # 2. GPU backends: /api/health has capacity.effective_total and /api/stats has gpu_capacity.
    gpu_settings = Settings(
        _env_file=None,
        parakeet_backend="cuda",
        parakeet_tdt_backend="cuda",
        whisper_backend="cpu",
        max_concurrent_calls=20,
    )
    gpu_state = ServerState(
        settings=gpu_settings,
        budget=WorkerBudget(gpu_settings.max_concurrent_calls, gpu_settings.reserve_slots),
    )
    server = serve_admin_http("127.0.0.1", 0, gpu_state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            health_doc = json.loads(resp.read().decode())
        assert health_doc["capacity"] == {
            "used": 0,
            "total": 20,
            "effective_total": 14,
            "admitting": True,
        }

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            stats_doc = json.loads(resp.read().decode())
        gpu_cap = stats_doc["gpu_capacity"]
        assert gpu_cap is not None
        assert gpu_cap["budget_mb"] == 3687
        assert gpu_cap["reserved_mb"] == 0
        assert gpu_cap["models"]["realtime_eou_120m-v1"] == {
            "per_call_mb": 260,
            "max_calls": 14,
            "effective_max_calls": 14,
        }
        assert gpu_cap["models"]["parakeet-tdt-0.6b-v3"] == {
            "per_call_mb": 1730,
            "max_calls": 2,
            "effective_max_calls": 2,
        }
        assert "whisper-base.en-q8_0" not in gpu_cap["models"]
        assert (
            health_doc["capacity"]["effective_total"]
            == gpu_cap["models"][gpu_settings.default_model]["effective_max_calls"]
        )
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_stats_json_endpoint_reflects_an_in_flight_transcribe_request() -> None:
    import json

    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]

        request_id = state.transcribe_sessions.start(model="whisper-base.en-q8_0")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        active_requests = doc["transcribe"]["active_requests"]
        assert len(active_requests) == 1
        assert active_requests[0]["id"] == request_id
        assert active_requests[0]["model"] == "whisper-base.en-q8_0"
        assert active_requests[0]["elapsed_sec"] >= 0

        state.transcribe_sessions.finish(request_id, ok=True)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        assert doc["transcribe"]["active_requests"] == []
        assert doc["transcribe"]["completed_total"] == 1
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_stats_json_endpoint_reflects_an_in_flight_diarization_request() -> None:
    import json

    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]

        request_id = state.diarization_sessions.start(device="cuda")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        active_requests = doc["diarization"]["active_requests"]
        assert len(active_requests) == 1
        assert active_requests[0]["id"] == request_id
        assert active_requests[0]["device"] == "cuda"
        assert active_requests[0]["elapsed_sec"] >= 0

        state.diarization_sessions.finish(request_id, ok=True)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        assert doc["diarization"]["active_requests"] == []
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_stats_json_endpoint_reflects_an_in_flight_tts_request() -> None:
    import json

    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]

        request_id = state.tts_sessions.start(model="kokoro-82m-v1", voice="af_heart", device="cpu")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        active_requests = doc["tts"]["active_requests"]
        assert len(active_requests) == 1
        assert active_requests[0]["id"] == request_id
        assert active_requests[0]["model"] == "kokoro-82m-v1"
        assert active_requests[0]["voice"] == "af_heart"
        assert active_requests[0]["elapsed_sec"] >= 0

        state.tts_sessions.finish(request_id, ok=True)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        assert doc["tts"]["active_requests"] == []
        assert doc["tts"]["completed_total"] == 1
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_v1_models_endpoint_lists_asr_and_diarization_and_tts_models() -> None:
    import json

    settings = Settings(_env_file=None, default_batch_model="parakeet-tdt-0.6b-v3")
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as resp:
            assert resp.status == 200
            assert "application/json" in resp.headers.get("Content-Type", "")
            doc = json.loads(resp.read().decode())

        assert doc["object"] == "list"
        by_id = {entry["id"]: entry for entry in doc["data"]}

        # Every ASR model in the registry is present, typed correctly, and
        # default_streaming / default_batch reflect default_model and default_batch_model.
        for key, spec in models.MODELS.items():
            assert key in by_id
            entry = by_id[key]
            assert entry["object"] == "model"
            assert entry["type"] == "asr"
            assert entry["model_chunk_ms"] == spec.model_chunk_ms
            assert entry["has_eou"] == spec.has_eou
            assert entry["default"] == (key == settings.default_model)
            assert entry["default_streaming"] == (key == settings.default_model)
            assert entry["default_batch"] == (key == settings.default_batch_model)
            assert entry["engine"] == spec.engine
            assert entry["streaming_capable"] == spec.streaming_capable
        assert sum(e["default"] for e in by_id.values() if e["type"] == "asr") == 1
        assert sum(e["default_streaming"] for e in by_id.values() if e["type"] == "asr") == 1
        assert sum(e["default_batch"] for e in by_id.values() if e["type"] == "asr") == 1

        asr_entries = [e for e in by_id.values() if e["type"] == "asr"]
        assert any(e["streaming_capable"] is True for e in asr_entries)
        assert any(e["streaming_capable"] is False for e in asr_entries)

        # Every diarization model in the registry is present too, typed
        # correctly, with exactly one marked default.
        for key, spec in diarization_models.DIARIZATION_MODELS.items():
            assert key in by_id
            entry = by_id[key]
            assert entry["object"] == "model"
            assert entry["type"] == "diarization"
            assert entry["gated"] == spec.gated
            assert entry["supports_num_speakers_hint"] == spec.supports_num_speakers_hint
            assert entry["default"] == (key == settings.diarization_model)
        assert sum(e["default"] for e in by_id.values() if e["type"] == "diarization") == 1

        # Every TTS model in the registry is present, typed correctly, with LS-21
        # capability discovery fields (mode, max_speakers, voices, instructions,
        # tags, vram_mb, exclusive_vram, installed, active, activatable).
        for key, spec in tts_models.TTS_MODELS.items():
            assert key in by_id
            entry = by_id[key]
            assert entry["object"] == "model"
            assert entry["type"] == "tts"
            assert entry["engine"] == spec.engine
            assert entry["sample_rate"] == spec.sample_rate
            assert entry["default_voice"] == spec.default_voice
            assert entry["supports_streaming"] == spec.supports_streaming
            assert entry["default"] == (key == settings.tts_model)
            assert entry["mode"] == spec.mode
            assert entry["max_speakers"] == spec.max_speakers
            assert entry["supports_instructions"] == spec.supports_instructions
            assert entry["supports_tags"] == list(spec.supports_tags)
            assert entry["exclusive_vram"] == spec.exclusive_vram
            assert "installed" in entry and "active" in entry and "activatable" in entry
            assert "unsupported_reason" in entry and "voices" in entry and "vram_mb" in entry
        assert sum(e["default"] for e in by_id.values() if e["type"] == "tts") == 1
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_stats_json_and_dashboard_reflects_warmed_workers() -> None:
    import json
    import time

    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))

    # Mock an STT standby worker in worker_pool
    class DummyStandbyWorker:
        class Key:
            model_key = "parakeet-tdt-1.1b"
            gguf_path = "/fake/parakeet.gguf"
            use_gpu = True
        key = Key()

        class Proc:
            pid = 4321

            def poll(self):
                return None

        proc = Proc()
        idle_since = time.monotonic() - 10.0

    state.worker_pool._workers[DummyStandbyWorker.key] = DummyStandbyWorker()  # type: ignore[assignment]

    # Mock a TTS warm worker in tts_worker_manager
    class DummyProc:
        pid = 8765

        def poll(self):
            return None

    state.tts_worker_manager._proc = DummyProc()  # type: ignore[assignment]
    state.tts_worker_manager._current_model = "kokoro-82m-v1"
    state.tts_worker_manager._current_device = "cpu"
    state.tts_worker_manager._last_active = time.monotonic() - 25.0

    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            assert resp.status == 200
            doc = json.loads(resp.read().decode())

        # STT pool snapshot
        assert doc["stt_worker_pool"]["standby_count"] == 1
        stt_snap = doc["stt_worker_pool"]["standby_workers"][0]
        assert stt_snap["model"] == "parakeet-tdt-1.1b"
        assert stt_snap["pid"] == 4321
        assert stt_snap["use_gpu"] is True

        # TTS warm worker snapshot
        tts_warm = doc["tts"]["warm_worker"]
        assert tts_warm is not None
        assert tts_warm["model"] == "kokoro-82m-v1"
        assert tts_warm["pid"] == 8765
        assert tts_warm["device"] == "cpu"
        assert tts_warm["busy"] is False

        # Unified warmed_workers
        warmed = doc["warmed_workers"]
        assert len(warmed) == 2
        stt_entry = next(w for w in warmed if w["service"] == "STT Standby")
        assert stt_entry["model"] == "parakeet-tdt-1.1b"
        assert stt_entry["pid"] == 4321
        assert stt_entry["device"] == "GPU"

        tts_entry = next(w for w in warmed if w["service"] == "TTS Warm")
        assert tts_entry["model"] == "kokoro-82m-v1"
        assert tts_entry["pid"] == 8765
        assert tts_entry["device"] == "CPU"
    finally:
        state.worker_pool._workers.clear()
        state.tts_worker_manager.stop()
        server.shutdown()



def test_nemotron_metrics_are_registered() -> None:
    dump = _dump()
    for name in (
        "live_stt_nemotron_queue_depth",
        "live_stt_nemotron_jobs_running",
        "live_stt_nemotron_preemptions_total",
        "live_stt_nemotron_requeues_total",
        "live_stt_nemotron_job_timeouts_total",
    ):
        assert name in dump, name


@pytest.mark.asyncio
async def test_stats_json_includes_nemotron_sidecar_and_queue() -> None:
    import json

    settings = Settings(_env_file=None)
    state = ServerState(settings=settings, budget=WorkerBudget(settings.max_concurrent_calls, settings.reserve_slots))
    server = serve_admin_http("127.0.0.1", 0, state)
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            doc = json.loads(resp.read().decode())
        nemo = doc["nemotron"]
        assert nemo["state"] == "unloaded"
        assert nemo["profile"] is None
        assert nemo["queue_depth"] == 0
        assert nemo["preemptions_total"] == 0
        assert nemo["requeues_total"] == 0
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as resp:
            models_doc = json.loads(resp.read().decode())
        entry = next(m for m in models_doc["data"] if m["id"] == "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B")
        assert entry["type"] == "diarization" and entry["engine"] == "nemotron_transcribe"
        assert entry["transcribes"] is True and entry["requires_cuda"] is False
        assert entry["max_speakers_supported"] == 8
        pyannote = next(m for m in models_doc["data"] if m["id"] == "pyannote/speaker-diarization-community-1")
        assert pyannote["transcribes"] is False and pyannote["requires_cuda"] is False
        # The dashboard renders these as badges.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode()
        assert "'transcript + speakers'" in html and "'speakers only'" in html
    finally:
        server.shutdown()


def test_retry_after_header_only_for_503_with_retry_hint() -> None:
    from live_stt.admin_http import _retry_after_headers

    assert _retry_after_headers(503, {"error": {"message": "x", "retry_after_sec": 120}}) == {"Retry-After": "120"}
    assert _retry_after_headers(503, {"error": {"message": "x"}}) is None
    assert _retry_after_headers(200, {"error": {"retry_after_sec": 5}}) is None
