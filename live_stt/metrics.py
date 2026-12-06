"""Prometheus metrics. All metrics live in this one module so a drifted
name/type/label set is a one-file diff to catch (see tests/test_metrics.py).

The estate already runs prom/prometheus and Grafana (home-docker-script's
litellm.yml / ha.yml) -- this adds a tenant rather than standing up new
infrastructure. Exposed at GET /metrics (live_stt/admin_http.py).

No ``stream_id`` (or anything call-identifying) as a label, anywhere:
unbounded cardinality and a PII vector. ``reason``/``outcome``/``kind`` are
small closed enums and are the only labels used.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Defaults top out at 10s, useless for calls that run 30-120 minutes.
STREAM_DURATION_BUCKETS = (60, 300, 900, 1800, 3600, 5400, 7200, 10800)
# .32 is nemotron's realtime budget (320ms/chunk) -- a bucket edge on purpose.
FEED_DURATION_BUCKETS = (0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.32, 0.5, 1, 2)

build_info = Gauge(
    "live_stt_build_info",
    "Build metadata; value is always 1, information is in the labels",
    ["version", "parakeet_ref", "backend", "model", "n_threads", "ggml_features"],
)
streams_active = Gauge("live_stt_streams_active", "Currently active calls")
streams_total = Counter(
    "live_stt_streams_total",
    "Completed calls",
    ["outcome"],  # ok|client_cancel|invalid_argument|resource_exhausted|unavailable|internal
)
stream_duration_seconds = Histogram(
    "live_stt_stream_duration_seconds",
    "Wall-clock call duration",
    buckets=STREAM_DURATION_BUCKETS,
)
audio_seconds_total = Counter("live_stt_audio_seconds_total", "Audio seconds successfully fed")
feed_duration_seconds = Histogram(
    "live_stt_feed_duration_seconds",
    "Per-feed worker round-trip latency",
    buckets=FEED_DURATION_BUCKETS,
)
model_load_duration_seconds = Histogram(
    "live_stt_model_load_duration_seconds", "Worker spawn-to-READY latency"
)
worker_restarts_total = Counter(
    "live_stt_worker_restarts_total",
    "Worker recycle events",
    ["reason"],  # rss_threshold|audio_cap|eou_opportunistic|crash
)
rotations_total = Counter(
    "live_stt_rotations_total", "Completed worker rotations", ["kind"]  # warm|cold
)
stream_init_failures_total = Counter(
    "live_stt_stream_init_failures_total", "Call failed before Ready", ["reason"]
)
asr_errors_total = Counter(
    "live_stt_asr_errors_total", "Worker-reported errors", ["code"]  # bucketed, never the raw message
)
admission_rejections_total = Counter(
    "live_stt_admission_rejections_total", "Rejected calls", ["reason"]  # no_capacity|draining
)
words_total = Counter("live_stt_words_total", "Finalized words -- volume without content")
transcript_chars_total = Counter(
    "live_stt_transcript_chars_total", "Finalized characters -- volume without content"
)
gpu_free_vram_mb = Gauge(
    "live_stt_gpu_free_vram_mb", "Free VRAM as last observed at admission time (CUDA backend only)"
)
diarization_sessions_active = Gauge(
    "live_stt_diarization_sessions_active", "Diarization requests currently running (pyannote inference in flight)"
)
diarization_requests_total = Counter(
    "live_stt_diarization_requests_total",
    "Completed diarization HTTP requests",
    ["outcome"],  # ok|failed|rejected_vram|timeout (timeout: Nemotron job queue, LS-19)
)
transcribe_sessions_active = Gauge(
    "live_stt_transcribe_sessions_active",
    "Batch transcription HTTP requests (POST /v1/audio/transcriptions) currently running",
)
transcribe_requests_total = Counter(
    "live_stt_transcribe_requests_total",
    "Completed batch transcription HTTP requests",
    ["outcome"],  # ok|failed|rejected_vram|rejected_capacity
)
tts_sessions_active = Gauge(
    "live_stt_tts_sessions_active",
    "TTS synthesis HTTP requests (POST /v1/audio/speech) currently running",
)
tts_requests_total = Counter(
    "live_stt_tts_requests_total",
    "Completed TTS HTTP requests",
    ["outcome"],  # ok|failed|rejected_vram|rejected_capacity
)
tts_chars_total = Counter(
    "live_stt_tts_chars_total",
    "Total characters synthesized via TTS",
)
# --- GPU TTS sidecars, exclusive-VRAM queue & preemption (LS-21, live_stt/tts_sidecar.py) ---
TTS_DURATION_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0, 180.0, 600.0)
TTS_RTF_BUCKETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
tts_sidecar_state = Gauge(
    "live_stt_tts_sidecar_state",
    "GPU TTS sidecar state per engine (1 for current state, 0 otherwise)",
    ["engine", "state"],  # unloaded|loading|ready|busy
)
tts_sidecar_vram_mb = Gauge(
    "live_stt_tts_sidecar_vram_mb",
    "Last observed or budgeted GPU VRAM (MiB) for a loaded TTS sidecar",
    ["engine"],
)
tts_queue_depth = Gauge(
    "live_stt_tts_queue_depth",
    "Exclusive-VRAM GPU TTS jobs waiting to start",
    ["engine"],
)
tts_preemptions_total = Counter(
    "live_stt_tts_preemptions_total",
    "Exclusive-VRAM GPU TTS jobs preempted by a live gRPC ASR call",
    ["engine"],
)
tts_requeues_total = Counter(
    "live_stt_tts_requeues_total",
    "Exclusive-VRAM GPU TTS jobs re-queued after preemption",
    ["engine"],
)
tts_sidecar_events_total = Counter(
    "live_stt_tts_sidecar_events_total",
    "GPU TTS sidecar lifecycle events",
    ["engine", "event"],  # load|load_failed|unload_idle|evicted|crash|preempted|model_switch
)
tts_synthesis_duration_seconds = Histogram(
    "live_stt_tts_synthesis_duration_seconds",
    "TTS synthesis wall-clock duration in seconds",
    ["engine", "mode"],  # mode: single|dialogue
    buckets=TTS_DURATION_BUCKETS,
)
tts_audio_seconds_total = Counter(
    "live_stt_tts_audio_seconds_total",
    "Total audio seconds generated by TTS",
    ["engine", "mode"],
)
tts_rtf = Histogram(
    "live_stt_tts_rtf",
    "TTS synthesis real-time factor (wall_sec / audio_sec)",
    ["engine", "mode"],
    buckets=TTS_RTF_BUCKETS,
)
# --- Nemotron-3.5-Transcribe sidecar + job queue (LS-19, live_stt/nemotron.py) ---
nemotron_queue_depth = Gauge("live_stt_nemotron_queue_depth", "Nemotron jobs waiting to start")
nemotron_jobs_running = Gauge("live_stt_nemotron_jobs_running", "Nemotron jobs currently running")
nemotron_sidecar_state = Gauge(
    "live_stt_nemotron_sidecar_state",
    "Nemotron sidecar state (1 for the current state, 0 otherwise)",
    ["state"],  # unloaded|loading|ready|busy
)
nemotron_preemptions_total = Counter(
    "live_stt_nemotron_preemptions_total", "Nemotron jobs preempted by a live gRPC call"
)
nemotron_requeues_total = Counter(
    "live_stt_nemotron_requeues_total", "Nemotron jobs put back at the head of the queue after preemption"
)
nemotron_sidecar_events_total = Counter(
    "live_stt_nemotron_sidecar_events_total",
    "Nemotron sidecar lifecycle events",
    ["event"],  # load|load_failed|unload_idle|evicted|recycled|crash|preempted|profile_switch
)
nemotron_job_timeouts_total = Counter(
    "live_stt_nemotron_job_timeouts_total", "Nemotron jobs that hit nemotron_job_timeout_sec (503 + Retry-After)"
)
nemotron_low_vote_seams_total = Counter(
    "live_stt_nemotron_low_vote_seams_total",
    "Window seams whose overlap vote fell below nemotron_seam_min_votes (reported in warnings)",
)

nemotron_word_speaker_repairs_total = Counter(
    "live_stt_nemotron_word_speaker_repairs_total",
    "Nemotron windows whose word speaker tags collapsed to one label and were relabelled from the turns",
)

stt_standby_workers_active = Gauge(
    "live_stt_stt_standby_workers_active",
    "Pre-warmed STT standby workers currently idle in memory",
)


def set_build_info(
    *, version: str, parakeet_ref: str, backend: str, model: str, n_threads: int, ggml_features: str
) -> None:
    build_info.labels(
        version=version,
        parakeet_ref=parakeet_ref,
        backend=backend,
        model=model,
        n_threads=str(n_threads),
        ggml_features=ggml_features,
    ).set(1)
