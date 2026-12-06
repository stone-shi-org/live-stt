"""Service settings. LSTT_-prefixed environment variables, via pydantic-settings
(the house config idiom -- see my-meeting-notes/app/config.py).

Fixed for the process lifetime -- read once at startup, not editable at
runtime like my-meeting-notes' RUNTIME_KEYS layer, since a running worker
pool cannot safely be resized or re-thresholded out from under active calls.
"""

from __future__ import annotations

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from live_stt.diarization_models import DEFAULT_DIARIZATION_MODEL_KEY
from live_stt.models import DEFAULT_BATCH_MODEL_KEY, DEFAULT_MODEL_KEY, MODELS, STREAMING_MODELS
from live_stt.tts_models import DEFAULT_TTS_MODEL_KEY


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LSTT_", env_file=".env", extra="ignore")

    grpc_host: str = "0.0.0.0"
    grpc_port: int = 50051
    admin_host: str = "0.0.0.0"
    admin_port: int = 8000

    # Per-ENGINE backend choice (LS-5): a single global `backend` field used
    # to force every engine onto the same cpu/cuda choice at once, which is
    # exactly the "no need all cpu or all gpu" gap raised on that ticket --
    # e.g. the live streaming (parakeet) engine on GPU while whisper's batch
    # HTTP path stays on CPU (or vice versa), independently. Mirrors the
    # precedent already set by diarization_device/tts_device below, which
    # were ALREADY independent per-subsystem fields for the same reason
    # (each runs as its own Python/torch process or its own worker binary,
    # not a single shared runtime). Each of the three ASR engines gets its
    # own field instead of reintroducing one shared switch:
    #   - parakeet_backend: the streaming realtime engine (live_stt_worker) --
    #     also what live_stt/servicer.py's Transcribe RPC gates VRAM
    #     admission on, since that RPC only ever spawns this engine
    #     (batch-only models are rejected before a worker is spawned).
    #   - whisper_backend: the batch-only whisper.cpp worker
    #     (live_stt_worker_whisper), reachable only via
    #     POST /v1/audio/transcriptions.
    #   - parakeet_tdt_backend: the batch-only Parakeet TDT worker
    #     (live_stt_worker_parakeet_tdt), same HTTP-only reachability.
    # "cpu" | "cuda" each -- an image/deploy choice, overridable per engine.
    parakeet_backend: str = "cpu"
    whisper_backend: str = "cpu"
    parakeet_tdt_backend: str = "cpu"
    # LS-13: separate default models for Streaming ASR (gRPC Transcribe,
    # restricted to streaming_capable=True models in live_stt/models.py) vs.
    # Batch ASR (POST /v1/audio/transcriptions, any registered ASR model
    # including batch-only parakeet_tdt and whisper models).
    default_model: str = DEFAULT_MODEL_KEY
    default_batch_model: str = DEFAULT_BATCH_MODEL_KEY
    models_dir: str = "/models"

    # SQLite-backed runtime settings store (LS-5). Lives under the same
    # already-mounted, already-writable ./data volume the backend-install
    # directory (a later LS-5 phase) and audio-dump ring buffer are reserved
    # for, so it survives `docker recreate` the same way. See
    # live_stt/settings_store.py: on first boot with no existing DB file, the
    # store is seeded ("migrated") from whatever this Settings instance
    # resolved to from env vars/.env/defaults; from then on the DB is the
    # ongoing source of truth for anything an operator has changed via the
    # admin Settings UI, and env vars/.env only matter for a fresh install's
    # initial values. Deliberately NOT threaded into plain `get_settings()`
    # itself (see that function's docstring) -- only the real service
    # entrypoint (live_stt/server.py) goes through the store, so every
    # existing test that constructs `Settings()`/`get_settings()` directly
    # for pure env-based behavior is completely unaffected by this field's
    # existence.
    db_path: str = "/app/data/live_stt.db"

    # LS-5 Phase 7b/7c: downloaded prebuilt-engine-artifact install
    # directory (live_stt/backends/installer.py) -- under the same
    # already-mounted ./data volume as db_path above, so an installed
    # backend survives `docker recreate` (LS-5's own explicit requirement).
    backends_dir: str = "/app/data/backends"
    # When True, a periodic background check (live_stt/backends/
    # upgrade_checker.py, wired in live_stt/server.py) auto-DOWNLOADS any
    # backend whose registry-pinned tag (live_stt/backends/registry.py)
    # isn't installed locally yet -- e.g. after a code/image update ships
    # a new pin. Never auto-ACTIVATES anything (installer.activate() is a
    # separate, explicit step) and never installs a tag this codebase
    # hasn't itself pinned/verified -- see upgrade_checker.py's docstring
    # for why blindly trusting upstream's own "latest" would defeat the
    # whole point of pinning. Defaults to False: an operator opts in.
    auto_upgrade_enabled: bool = False
    upgrade_check_interval_sec: float = 21600.0  # 6h

    # LS-5 (post-7d extension): runtime-installed diarization ENGINE
    # dependency trees (live_stt/diarization_installer.py) -- the same
    # "one image, install what you need at runtime" idea as backends_dir
    # above, extended from ASR's compiled C++ artifacts to diarization's
    # heavy Python dependency trees (pyannote.audio+torch,
    # nemo_toolkit[asr]). Before this, getting diarization at all meant a
    # separate baked image (runtime-cuda-diarize / -sortformer) chosen at
    # BUILD time -- exactly the per-capability image-tag proliferation
    # LS-5 set out to eliminate for cpu/cuda, just not yet applied to this
    # corner. Under the same already-mounted ./data volume as db_path/
    # backends_dir, so an installed engine survives `docker recreate`.
    diarization_deps_dir: str = "/app/data/diarization-deps"

    # Matches the Dockerfile runtime stage's layout (worker binary + its
    # ggml .so's copied into the same directory so the $ORIGIN rpath baked
    # in at link time resolves them -- see CLAUDE.md). worker_ggml_lib_dir
    # is None in that case: LD_LIBRARY_PATH is not needed and not set.
    # Native/dev use (scripts/build_worker.sh's output layout) needs it,
    # since worker/build/live_stt_worker and worker/build-parakeet/.../ggml
    # aren't co-located there.
    worker_bin: str = "/app/worker/live_stt_worker"
    worker_ggml_lib_dir: str | None = None

    # The whisper engine's own binary/lib-dir pair, parallel to the two
    # fields above -- see live_stt/session.py's _spawn_worker, which picks
    # between this pair and the one above by ModelSpec.engine.
    # live_stt_worker_whisper is a self-contained static executable (its
    # vendored ggml links fully static, unlike parakeet's -- verified by
    # actually building it, see worker/CMakeLists.txt), so
    # worker_ggml_lib_dir_whisper is expected to stay None even in
    # native/dev use, unlike worker_ggml_lib_dir above.
    worker_bin_whisper: str = "/app/worker/whisper/live_stt_worker_whisper"
    worker_ggml_lib_dir_whisper: str | None = None

    # Parakeet TDT batch worker binary/lib-dir pair.
    worker_bin_parakeet_tdt: str = "/app/worker/live_stt_worker_parakeet_tdt"
    worker_ggml_lib_dir_parakeet_tdt: str | None = None

    # tools/thread_sweep.py (Phase 1 Gate B), measured on THIS repo's 6-core
    # dev host, single-stream-at-a-time (not concurrent -- see CLAUDE.md's
    # caveat about contention): n_threads=1 gave rtfx=2.48 and, because
    # per-thread returns were sharply sub-linear (n_threads=4 only reached
    # rtfx=5.54, 2.2x for 4x the threads), the highest AGGREGATE throughput
    # (W * rtfx) came from running MORE single-threaded workers, not fewer
    # multi-threaded ones. Re-run the sweep on the actual deployment box --
    # these numbers are dev-host-only and not a production capacity signal.
    n_threads_per_worker: int = 1
    # UNMEASURED -- no Gate-B-style sweep has been run for whisper. The
    # reasoning above (favor many single-threaded workers) was specific to
    # Parakeet's persistent per-call STREAM; whisper's worker is a one-shot
    # batch job per HTTP request, where per-call latency (favoring more
    # threads on the one job) plausibly matters more than aggregate
    # multi-stream throughput -- but that's a hypothesis, not a measurement.
    # Revisit with a real sweep before trusting this default under load.
    n_threads_whisper: int = 4
    n_threads_parakeet_tdt: int = 4
    # Encoder self-attention window for the batch TDT worker, passed to it as
    # PARAKEET_ATT_CONTEXT (NeMo rel_pos_local_attn [W,W], W<=128). parakeet.cpp
    # otherwise uses FULL attention, O(T^2) memory, for anything up to 8192
    # encoder frames (~11 min) and only switches to local attention beyond that
    # -- a threshold sized for big GPUs. Measured on the 4GB Quadro P1000: full
    # attention needed a 5.05 GB compute buffer for a 358s file and 14.0 GB for
    # 600s (quadratic: 2.77x for 1.68x the length), so any upload past ~3 min
    # died with cudaMalloc out of memory. 128 = NeMo's own long-form setting;
    # clips under ~20s fit inside the window, so their output is unchanged.
    # 0 = leave it to parakeet.cpp's auto threshold.
    parakeet_tdt_att_context: int = 128
    # LS-14: Optional overrides for windowed batch inference on batch-only
    # models (parakeet_tdt, whisper). None => use ModelSpec.batch_window_sec /
    # ModelSpec.batch_overlap_sec (90s/5s for TDT, 120s/5s for whisper).
    batch_window_sec: float | None = None
    batch_overlap_sec: float | None = None
    max_concurrent_calls: int = 3
    # Admission always reserves this many slots so a mid-call rotation has
    # somewhere to put its overlap shadow. Never hand the reserve to a call.
    reserve_slots: int = 1

    # Warmed-up STT engine idle timeout in seconds (LS-10).
    # When > 0, pre-warmed standby workers and loaded models are kept warm across
    # requests and automatically terminated/unloaded after this many seconds of
    # inactivity, eliminating cold starts (~0.5s-5s) on subsequent streaming gRPC
    # calls and batch HTTP requests while reclaiming 100% of host RAM and GPU VRAM
    # once idle. When 0, standby caching is disabled (one-shot mode).
    stt_idle_timeout_sec: float = 600.0

    # Rotation triggers (see live_stt/pool/supervisor.py). RSS is primary and
    # backend-agnostic; audio_cap is the deterministic fallback.
    #
    # tools/leak_curve.py (Phase 1 Gate A), measured on THIS repo's CPU build:
    # ~0.08 MB leaked per audio-second fed (600s runs, both silence and real
    # speech, see CLAUDE.md) -- roughly 200-500x BELOW the 19-41 MB/s the
    # upstream issue (mudler/parakeet.cpp#63) reports, which was only ever
    # measured on a CUDA Jetson build. At this rate a 2-hour call leaks only
    # ~35 MB, not tens of GB, so rotate_after_sec below is sized generously
    # rather than defensively -- the RSS watchdog is the real safety net, not
    # a tightly-tuned deadline. Re-measure before a CUDA (Phase 5) rollout;
    # do not assume this number transfers to that backend.
    worker_rss_soft_kb: int = 2_400_000  # ~2.3 GB
    rotate_after_sec: float = 3600.0
    rotation_overlap_sec: float = 10.0  # > ~4.5s left context (att_context [70,1] @ 80ms/frame)

    # Phase 5, CUDA only. 10.100.0.50 (verified via nvidia-smi over SSH: one
    # RTX 3090, 24GB) is a SHARED box -- it also runs LocalAI and other GPU
    # workloads, so this must be a conscious budget, not "assume the whole
    # card". A CUDA allocation failure is an abort(), not a catchable
    # exception (see CLAUDE.md), so under-provisioning this crashes a
    # worker process, not just slows one down. Checked by live_stt/gpu.py
    # via `nvidia-smi --query-gpu=memory.free`, not pynvml -- avoids a new
    # dependency for one query, and nvidia-smi is already present in any
    # nvidia/cuda-based image.
    #
    # Per-model since the P1000 swap (see live_stt/vram.py): an ASR model's
    # own measured `ModelSpec.vram_mb` is what admission requires.
    # vram_per_worker_mb is only the FALLBACK for a model with no figure, and
    # vram_overrides ({model_key: MB}) the explicit per-model override (also
    # used for diarization/TTS keys). The reserve is card-relative:
    # max(vram_reserve_mb, vram_reserve_pct% of total VRAM). All hot-reloadable.
    vram_per_worker_mb: int = 3000
    vram_reserve_mb: int = 256  # absolute floor of the headroom kept free for other tenants
    vram_reserve_pct: float = 10.0  # ...or this share of the card, whichever is larger
    vram_overrides: dict[str, int] = {}

    # Backpressure / drift (live_stt/session.py's AudioRing + watchdog).
    queue_max_sec: float = 8.0
    ring_history_sec: float = 60.0
    warn_behind_sec: float = 5.0
    abort_behind_sec: float = 30.0

    # Call lifecycle.
    max_call_sec: float = 9000.0  # 150 min
    idle_timeout_sec: float = 60.0
    finalize_timeout_sec: float = 30.0
    drain_timeout_sec: float = 300.0  # compose's stop_grace_period must exceed this

    # Redaction (live_stt/redaction.py). Two independent switches: logging any
    # recoverable transcript text, or persisting audio, both require
    # allow_pii=True as well -- one env var should never be a single typo away
    # from logging every phone call in the building.
    transcript_log: str = "off"  # off | hash | sample:1inN | full
    audio_dump: str = "off"  # off | on_error | always
    allow_pii: bool = False

    # Post-call speaker diarization (live_stt/diarization.py). Confirmed via
    # the model card that pyannote/speaker-diarization-community-1 processes
    # a whole clip in one pass (pipeline("audio.wav") / pipeline({"waveform":
    # ..., "sample_rate": ...})) -- there is no incremental-feed API, so this
    # cannot run inline in Transcribe() the way the ASR worker does. It only
    # ever runs AFTER a call ends, against a recorded WAV -- which itself
    # requires audio_dump above (and therefore allow_pii=True) to have
    # produced one; there is deliberately no separate PII gate here, it just
    # inherits audio_dump's. Output is mapped into the same
    # {num_speakers, segments, speakers} JSON shape as
    # my-meeting-notes/app/services/diarize.py's LocalAI-compatible client
    # (house convention), not pyannote's native Annotation/RTTM shape.
    #
    # A REGISTRY KEY (live_stt/diarization_models.py), not a raw HF repo
    # string passed straight through unvalidated -- mirrors default_model
    # above / live_stt.models.resolve() for ASR. Resolved (and rejected, if
    # unknown) by live_stt.diarization.load_pipeline before pyannote.audio
    # is ever touched.
    diarization_model: str = DEFAULT_DIARIZATION_MODEL_KEY
    # Gated model on HuggingFace (CC-BY-4.0, requires accepting pyannote's
    # terms and passing a token) -- kept as its own field, never folded into
    # diarization_model, so a log line that prints the model id never leaks it.
    diarization_hf_token: str | None = None
    # --- Speaker-count hints, three independent knobs -------------------
    #
    # diarization_num_speakers: an EXACT count, forwarded as pyannote's
    # `num_speakers=`. Only safe when the caller actually KNOWS the true
    # count for THIS call (e.g. a UI where a user confirmed "this was a
    # two-person call") -- an exact hint that's WRONG is worse than no hint
    # at all. Measured for real, not assumed: a real 3-speaker NOTSOFAR-1
    # meeting (MTG_32063, see CLAUDE.md/tools/speaker_count_experiment.py)
    # was diarized with num_speakers hardcoded to 2 (this field's OLD
    # default) -- frame-level agreement against ground truth dropped to
    # 0.675 (the worst of six configs tested) and one real speaker's
    # cluster purity collapsed to 0.40 (that person's speech ends up
    # attributed to the wrong name more often than not). Defaults to None
    # -- do NOT hardcode this to 2 "because most calls are two-party";
    # that exact failure mode is what the measurement above demonstrates.
    # Has no effect on min/max below when set (pyannote's own contract).
    diarization_num_speakers: int | None = None
    # diarization_min_speakers / diarization_max_speakers: a BOUND, not a
    # guess, forwarded as pyannote's `min_speakers=`/`max_speakers=` --
    # only used when diarization_num_speakers is None. Pyannote's actual
    # clustering (VBxClustering for the registered community-1 model,
    # confirmed by reading the installed pyannote.audio source) already
    # auto-estimates the speaker count and only forces a re-cluster when
    # that estimate falls OUTSIDE [min, max]. Measured for real on the same
    # MTG_32063 meeting: min=1,max=5 (a band bracketing the true count of 3)
    # produced output BYTE-IDENTICAL to passing no hint at all -- this is a
    # true no-op when the band is already correct, and only clamps a
    # pathological auto-estimate at the extremes. Defaults (1, 6) are a
    # generous telephony-to-small-meeting band, not independently tuned --
    # only one meeting/one true-count value has been measured so far (see
    # CLAUDE.md); revisit if this service starts handling larger calls.
    diarization_min_speakers: int | None = 1
    diarization_max_speakers: int | None = 6
    # "cpu" | "cuda". Independent of the ASR engines' own parakeet_backend/
    # whisper_backend/parakeet_tdt_backend settings above -- pyannote.audio
    # runs in this Python process via torch, not in a C++ worker, so a CUDA
    # ASR deployment and a CPU diarization deployment (or vice versa) are
    # separate choices. Unlike those ASR settings, this ALSO never needs an
    # install/activate step the way the C++ engines do (LS-5's
    # live_stt/backends/ mechanism) -- pyannote/torch already ship as ONE
    # pip package that runs on either device (see requirements-
    # diarization.txt), so there's no separate cpu/cuda artifact to
    # download at all. This field is just the DEFAULT: `POST
    # /v1/audio/diarization`'s optional `device` field
    # (live_stt/diarize_http.py) overrides it per request ("on the fly"),
    # and `tools/diarize_call.py --device` does the same for the CLI.
    # Measured for real on a 6-core CPU dev host against a 358s NOTSOFAR-1
    # meeting: 312.8s wall time (~0.87x realtime) -- see CLAUDE.md. Defaults
    # to "cpu" since that's what's actually been exercised most; opt into
    # "cuda" only on a box that actually has a CUDA-capable GPU and driver.
    diarization_device: str = "cpu"
    # VRAM required to admit a diarization request when diarization_device
    # is "cuda" -- checked against live_stt.gpu.free_vram_mb() the same way
    # servicer.py already gates ASR admission, since a CUDA allocation
    # failure is an abort(), not a catchable exception (see CLAUDE.md).
    # Measured for real on 10.100.0.50's RTX 3090 (nvidia-smi
    # --query-compute-apps, isolated to the live-stt process's own PID):
    # ~12.3GB held after a single diarization call over a ~6-minute
    # NOTSOFAR-1 recording, and a second back-to-back call used essentially
    # the same (12262 -> 12270 MiB) rather than growing further -- PyTorch's
    # CUDA caching allocator sizing itself once to the batched
    # sliding-window peak for that file length and reusing it, not a leak.
    # 13000 leaves a ~700MB margin above the one real measurement available;
    # NOT yet tested across a range of audio durations, and VRAM plausibly
    # scales with file length (bigger batched windows for longer audio) --
    # re-measure with a much longer recording before trusting this on calls
    # significantly longer than ~6 minutes.
    # Since live_stt/vram.py: FALLBACK only, for a diarization model with no
    # `DiarizationModelSpec.vram_mb` (both registered models have one).
    diarization_vram_mb: int = 13000

    # Subprocess worker isolation for post-call diarization.
    # When True (default), diarization inference executes in an isolated short-lived
    # child process so that upon completion, 100% of GPU VRAM (including CUDA driver
    # context) is reclaimed by the operating system.
    diarize_in_subprocess: bool = True

    # --- Nemotron-3.5-Transcribe-30B-A4B (LS-19 / LS-20, live_stt/nemotron.py) ---
    # Speaker-attributed post-call transcripts on POST /v1/audio/diarization
    # (model="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"), served by a
    # NeMo-Speech.cpp `nemo-speech serve` sidecar on 127.0.0.1. Runs on CPU or
    # CUDA according to the active "nemo_speech" backend flavor.
    # nemotron_bin: explicit path to the nemo-speech binary. None = the active
    # "nemo_speech" backend install (POST /api/backends/install + activate,
    # live_stt/backends/registry.py), at <install dir>/bin/nemo-speech.
    nemotron_bin: str | None = None
    # Directory holding the decoder + encoder GGUFs. None = models_dir.
    nemotron_models_dir: str | None = None
    # Sidecar HTTP port on 127.0.0.1. 0 = pick a free port at each start.
    nemotron_port: int = 0
    # Unload (SIGTERM) after this long with no job. Measured: exit in 0.7 s on
    # CUDA (card VRAM back to baseline), 1.7 s on CPU. 0 = unload as soon as
    # the queue is empty.
    nemotron_idle_timeout_sec: float = 300.0
    # How long a load may take to report GET /ready. Measured 16.6 s cold on
    # CUDA, 14 s on CPU.
    nemotron_ready_timeout_sec: float = 180.0
    # Recycle the process after this many requests (the word-timestamp buffer
    # only grows). A long-profile request always recycles. 0 = never.
    nemotron_recycle_after_requests: int = 20
    # Total time an HTTP request may wait for its job (queued, re-queued after
    # preemption, and running). Hitting it returns 503 with Retry-After. On
    # CPU (LS-20), the per-job budget adds nemotron_cpu_timeout_per_audio_sec *
    # duration_sec because CPU inference runs at ~1x realtime.
    nemotron_job_timeout_sec: float = 1800.0
    # CUDA profile selection by duration. short: 4 slots, max_context 32768
    # tokens (measured cap ~29.4 min). long: 1 slot, fresh process, 45 min
    # measured OK, 50 min crashed -- a hard limit, refused rather than attempted.
    nemotron_short_max_sec: float = 1620.0  # 27 min
    nemotron_long_max_sec: float = 2700.0  # 45 min
    # Over nemotron_long_max_sec (CUDA) or nemotron_cpu_max_sec (CPU):
    # overlapping windows, speakers matched across windows by overlap vote.
    nemotron_window_sec: float = 2400.0  # 40 min
    nemotron_window_overlap_sec: float = 300.0  # 5 min
    # A seam whose overlap vote paired fewer words than this gets a
    # "warnings" entry (LS-19 seam test: >=100 lost 0.011 cpWER, <100 lost 0.136).
    nemotron_seam_min_votes: int = 100
    # Exclusive-model admission (CUDA): free VRAM must cover the profile figure
    # plus this margin (no card-relative reserve -- see vram.admit_exclusive).
    nemotron_vram_margin_mb: int = 64
    # After a live call preempts a running job: how long to wait for the
    # sidecar's VRAM to come back before re-checking the call's admission.
    nemotron_preempt_wait_sec: float = 5.0
    # CPU execution profile (LS-20, active flavor "nemo_speech:cpu"):
    # threads passed as asr.backend.threads (capped at container/host CPUs).
    nemotron_cpu_threads: int = 16
    # Single-pass duration cap on CPU (max_context 32768 tokens caps at ~29.4
    # min; recordings over this use the overlapping-window path on CPU).
    nemotron_cpu_max_sec: float = 1620.0  # 27 min
    # Minimum available RAM (MiB) required to admit a CPU Nemotron job.
    # Measured on homesrv: cgroup anon peak 16.9 GB + page cache headroom.
    nemotron_cpu_ram_mb: int = 24000
    # Additional job timeout budget on CPU per second of input audio (~1x
    # realtime measured on Ryzen 9 5900XT; 3x leaves generous headroom).
    nemotron_cpu_timeout_per_audio_sec: float = 3.0

    # Text-to-Speech (TTS) configuration (live_stt/tts.py).
    # tts_model: key from live_stt/tts_models.py (default: kokoro-82m-v1)
    tts_model: str = DEFAULT_TTS_MODEL_KEY
    tts_voice: str = "af_heart"
    tts_device: str = "cpu"  # "cpu" | "cuda"
    tts_vram_mb: int = 1500  # fallback admission figure (cuda) for a TTS model without measured_peak_vram_mb
    tts_in_subprocess: bool = True
    # Warmed-up engine cache idle timeout in seconds (LS-9).
    # When > 0, the loaded engine / worker process is kept warm across requests
    # and automatically unloaded/terminated after this many seconds of inactivity,
    # eliminating cold starts (~5s for Kokoro) on subsequent requests while
    # still reclaiming 100% of memory/VRAM once idle. When 0, the engine/worker
    # is unloaded immediately after each request (one-shot).
    tts_idle_timeout_sec: float = 600.0
    # Runtime-installed TTS engine dependency trees (live_stt/tts_installer.py),
    # same "one image, install what you need" mechanism as
    # diarization_deps_dir above -- kokoro/piper are deliberately NOT baked
    # into requirements.txt (see requirements-tts-kokoro.txt/
    # requirements-tts-piper.txt). Under the same already-mounted ./data
    # volume as db_path/backends_dir/diarization_deps_dir, so an installed
    # engine survives `docker recreate`.
    tts_deps_dir: str = "/app/data/tts-deps"
    # --- LS-21: Expressive & Multi-Speaker GPU TTS Sidecars ---
    # Optional override for pre-downloaded GPU TTS model weights (defaults to
    # <models_dir>/tts when present, falling back to HF_HOME).
    tts_models_dir: str | None = None
    # Optional override for reference voice clips (defaults to scanning
    # <models_dir>/tts-voices then <data_dir>/tts-voices).
    tts_voices_dir: str | None = None
    # Idle unload timeout (seconds) for GPU TTS sidecars. SIGTERM frees 100% of
    # VRAM within seconds; 0 unloads immediately once the queue is empty.
    tts_sidecar_idle_timeout_sec: float = 300.0
    # Max seconds to wait for a GPU TTS sidecar to report GET /ready.
    tts_sidecar_ready_timeout_sec: float = 300.0
    # Total budget (queued + re-queued + running) for exclusive-VRAM dialogue
    # jobs (moss-ttsd-8b, vibevoice-7b) before returning 503 + Retry-After.
    tts_exclusive_job_timeout_sec: float = 1200.0
    # Margin (MiB) added on top of measured peak VRAM for vram.admit_exclusive.
    tts_exclusive_vram_margin_mb: int = 256
    # Wait budget (seconds) after SIGTERM for preempted exclusive TTS VRAM to
    # reappear in nvidia-smi before re-checking the incoming live ASR call.
    tts_preempt_wait_sec: float = 5.0
    # Maximum aggregate character count accepted by POST /v1/audio/speech/dialogue.
    tts_dialogue_max_chars: int = 20000
    # Precision / quantization options for 24 GB exclusive-VRAM Tier 2 engines.
    tts_moss_quantization: str = "bf16"  # "bf16" | "8bit" | "4bit"
    tts_vibevoice_quantization: str = "bf16"  # "bf16" | "8bit"
    # Optional HF repo/path override for VibeVoice-7B mirror (1.5B refused).
    tts_vibevoice_repo: str | None = None

    @model_validator(mode="after")
    def _check_grace_period(self) -> "Settings":
        if self.finalize_timeout_sec > self.drain_timeout_sec:
            raise ValueError("finalize_timeout_sec must not exceed drain_timeout_sec")
        if self.tts_idle_timeout_sec < 0:
            raise ValueError("tts_idle_timeout_sec must be non-negative")
        if self.tts_sidecar_idle_timeout_sec < 0:
            raise ValueError("tts_sidecar_idle_timeout_sec must be non-negative")
        if self.tts_sidecar_ready_timeout_sec <= 0:
            raise ValueError("tts_sidecar_ready_timeout_sec must be positive")
        if self.tts_exclusive_job_timeout_sec <= 0:
            raise ValueError("tts_exclusive_job_timeout_sec must be positive")
        if self.tts_exclusive_vram_margin_mb < 0:
            raise ValueError("tts_exclusive_vram_margin_mb must be non-negative")
        if self.tts_preempt_wait_sec <= 0:
            raise ValueError("tts_preempt_wait_sec must be positive")
        if self.tts_dialogue_max_chars <= 0:
            raise ValueError("tts_dialogue_max_chars must be positive")
        if self.tts_moss_quantization not in ("bf16", "8bit", "4bit"):
            raise ValueError("tts_moss_quantization must be one of 'bf16', '8bit', '4bit'")
        if self.tts_vibevoice_quantization not in ("bf16", "8bit"):
            raise ValueError("tts_vibevoice_quantization must be one of 'bf16', '8bit'")
        if self.nemotron_idle_timeout_sec < 0:
            raise ValueError("nemotron_idle_timeout_sec must be non-negative")
        if not 0 < self.nemotron_short_max_sec <= self.nemotron_long_max_sec:
            raise ValueError("nemotron_short_max_sec must be positive and <= nemotron_long_max_sec")
        if not 0 < self.nemotron_window_sec <= self.nemotron_long_max_sec:
            raise ValueError(
                "nemotron_window_sec must be positive and <= nemotron_long_max_sec "
                "(a window over the long limit would be attempted in one pass)"
            )
        if not 0 <= self.nemotron_window_overlap_sec < self.nemotron_window_sec:
            raise ValueError("nemotron_window_overlap_sec must be >= 0 and < nemotron_window_sec")
        if self.nemotron_cpu_threads <= 0:
            raise ValueError("nemotron_cpu_threads must be positive")
        if self.nemotron_cpu_max_sec <= 0:
            raise ValueError("nemotron_cpu_max_sec must be positive")
        if self.nemotron_window_overlap_sec >= self.nemotron_cpu_max_sec:
            raise ValueError("nemotron_window_overlap_sec must be < nemotron_cpu_max_sec")
        if self.nemotron_cpu_ram_mb < 0:
            raise ValueError("nemotron_cpu_ram_mb must be non-negative")
        if self.nemotron_cpu_timeout_per_audio_sec < 0:
            raise ValueError("nemotron_cpu_timeout_per_audio_sec must be non-negative")
        if self.stt_idle_timeout_sec < 0:
            raise ValueError("stt_idle_timeout_sec must be non-negative")
        if self.batch_window_sec is not None and self.batch_window_sec < 0:
            raise ValueError("batch_window_sec must be non-negative")
        if self.batch_overlap_sec is not None and self.batch_overlap_sec < 0:
            raise ValueError("batch_overlap_sec must be non-negative")
        if (
            self.batch_window_sec is not None
            and self.batch_window_sec > 0
            and self.batch_overlap_sec is not None
            and self.batch_overlap_sec >= self.batch_window_sec
        ):
            raise ValueError("batch_overlap_sec must be strictly less than batch_window_sec")
        if self.default_model not in MODELS:
            raise ValueError(
                f"unknown default_model {self.default_model!r}; available streaming models: "
                f"{sorted(STREAMING_MODELS)}"
            )
        if not MODELS[self.default_model].streaming_capable:
            raise ValueError(
                f"default_model {self.default_model!r} is batch-only (streaming_capable=False); "
                "use default_batch_model for batch ASR, and pick a streaming-capable model for default_model: "
                f"{sorted(STREAMING_MODELS)}"
            )
        if self.default_batch_model not in MODELS:
            raise ValueError(
                f"unknown default_batch_model {self.default_batch_model!r}; available models: {sorted(MODELS)}"
            )
        return self


def get_settings() -> Settings:
    """Pure env/.env/defaults construction -- deliberately untouched by the
    SQLite settings store (live_stt/settings_store.py). Every existing
    caller (tests, one-off scripts, anything wanting deterministic
    env-based behavior) keeps working exactly as before. The real service
    entrypoint (live_stt/server.py) calls
    live_stt.settings_store.load_effective_settings() instead, which uses
    this function's result as both the migration seed and the fallback for
    any field not (yet) overridden in the store.
    """
    return Settings()
