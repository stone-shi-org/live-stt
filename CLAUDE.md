# CLAUDE.md

Streaming ASR service wrapping [parakeet.cpp](https://github.com/mudler/parakeet.cpp)'s streaming
C API, exposed over bidirectional gRPC to a Python telephony application. A second engine,
[whisper.cpp](https://github.com/ggerganov/whisper.cpp), was added later for batch-only
transcription (`POST /v1/audio/transcriptions` only, never the streaming RPC below — see "Second
engine: whisper.cpp") — the invariant right below is still the accurate description of the gRPC
path, which whisper never participates in:

```
one phone call = one gRPC Transcribe stream = one logical ASR session
```

## Serious open risk — read this before trusting rotation or crash recovery

**Starting a fresh parakeet.cpp stream at certain audio content can cause it to silently drop
several SECONDS of clear, present speech partway through the stream — with no error, no warning,
just missing words. Found while testing Phase 3's rotation end to end against the real model, and
confirmed to be an upstream/engine behavior, not a bug in this codebase's rotation logic.**

**Reproduction** (`tools/repro_stream_start_dropout.py`, verified working as of this writing):
against `~/src/transcript/output.wav` (16kHz mono, verified fixture), a **single worker process
with zero rotation/dual-feed/promotion code involved** — just `parakeet_capi_stream_begin` fed
audio starting at file offset **8.00s** — never transcribes "yes yes absolutely ok perfect well
yeah" (7 words, ~3.6s of unambiguous speech that occurs ~10 seconds into that stream, at absolute
file position ~18.08-21.68s). The exact same worker, model, and code, started at file offset
**7.84s or 8.16s instead — each only 160ms away** — transcribes those same words correctly. Six
offsets 160ms apart were probed; only the one landing exactly on 8.00s (= 50 model chunks = 100
encoder frames from file start, suspiciously round numbers) failed:

| start offset | "yes yes absolutely..." transcribed? |
|---|---|
| 7.68s | yes |
| 7.84s | yes |
| **8.00s** | **NO — silently dropped** |
| 8.16s | yes |
| 8.32s | yes |
| 8.48s | yes |

This was discovered because a rotation test showed a duplicated/missing word at a cutover seam.
Investigation ruled out every piece of this codebase's own logic, in order: (1) the dedup slack
window, (2) EOU-triggered vs deadline-only cutover (forced deadline-only, bug persisted), (3) the
shadow-worker dual-feed/promotion mechanism itself (a hand-rolled two-process dual-feed-then-kill
reproduction, bypassing `session.py` entirely, showed the SAME drop), (4) finally isolated to a
**single worker, no dual-feed, no promotion at all** — just sensitive to which exact sample its
own stream happens to start on. See git history around this entry for the elimination sequence if
reproducing the investigation.

**Why this matters more than it might first appear:** it is not a resource/timing problem with a
graceful degradation path (like the #63 leak) — it is a **silent correctness failure**. The engine
returns well-formed, HTTP-200-shaped JSON either way; there is no error to catch, no status to
check, no signal that anything went wrong. Both **rotation** (a shadow worker begins a fresh
stream at whatever sample happens to be current when a threshold trips) and **crash recovery** (a
replacement worker begins a fresh stream at whatever sample was live when the crash happened)
create a brand-new stream at an **effectively arbitrary, uncontrolled audio offset** relative to
the call's content — exactly the condition this bug needs. Neither the dedup logic nor any check
currently in this codebase would catch it if it fires in production: the transcript would just be
missing words, indistinguishable from the model simply mis-hearing something.

**Frequency, characterized** (`tools/sweep_stream_start_dropout.py`, results saved at
`tools/sweep_results_example.csv`): built one continuous 82s baseline transcript with word
timestamps, then swept 376 fresh-stream start offsets 160ms apart across the first 62s of the same
file, each fed a 20s window, scoring word recall against the baseline in the matching absolute-time
range (3s startup grace, 0.75s timing tolerance). **3 of 376 offsets (0.8%) scored recall < 0.6**
(0.406, 0.542, 0.558), with a wider band of offsets around 17.4–18.0s scoring a consistently
moderate ~0.61–0.63 — a softer version of the same failure, not just sweep noise. Spot-checked the
worst (offset 29.68s, recall 0.406) word-by-word against the baseline: the candidate cleanly
**drops "twenty thirty minutes or so and i just wanted to informally contact to chat a little bit
more about what's going on here at reddit" in its entirety** (~10s, 15 words), then resumes and
matches the baseline closely from "our business as well as..." onward — the exact same
clean-block-of-silence shape as the original single-offset repro, not a diffuse mismatch.

**The specific bad offsets are NOT fixed properties of the audio alone — they shift with
`n_threads`.** The original repro (8.00s failing, 7.84s/8.16s fine) used `n_threads=4`; this sweep
used `n_threads=1` throughout and did not flag 8.00s at all (nearby grid points 7.92s/8.08s both
scored ~0.96), instead flagging different nearby offsets (8.72s among them). Since ggml's threaded
reduction order changes floating-point summation order, and floating-point addition is not
associative, this points to a **genuine numerical near-tie in some incremental decoding decision**
(plausibly the RNN-T joint network's blank/non-blank gate, or a chunked-attention boundary weight)
that a few ULPs of difference can tip either way — and tipping it the "wrong" way apparently drives
the decoder into a state it takes several seconds to recover from. This also means the specific
offsets found here are not portable to a different `n_threads`, a different quantization, a
different CPU (SIMD reduction order), or a GPU build — only the *rate* (very roughly ~1% of
arbitrary restart points, on this one file) is likely to be a useful estimate, and even that should
not be assumed to generalize without testing on more content.

*One data point consistent with the above, added during Phase 5 (see "GPU and multilingual"
below): the original failing configuration — offset 8.00s, `n_threads=4`, same file — was re-run on
the CUDA backend on the real RTX 3090 and did **NOT** drop the words ("yes yes absolutely okay
perfect well yeah" transcribed correctly). That is exactly what the backend-specific-reduction-order
theory predicts (CUDA's parallel reduction order differs entirely from CPU's threaded one), so it
**supports** that theory and **does not** mean CUDA is immune — no offset sweep has been run on
CUDA at all, so the ~1% rate is unmeasured on that backend and must be assumed to still apply, at
different offsets. Nothing here changes the status below.*

**Status: unresolved, not yet reported upstream, not mitigated in code.** The rotation state
machine itself (triggers, budget/reserve accounting, dual-feed bookkeeping, EOU/deadline cutover,
crash recovery, seam dedup) is fully implemented and passes 6/6 tests against a controllable fake
worker (`tests/test_rotation.py`) that exercise every structural path correctly. What is NOT
proven safe is what happens when a REAL rotation or crash-recovery lands a fresh stream on a "bad"
starting offset in production — and at a measured ~1% incidence, this is not a theoretical edge
case: a service doing dozens of rotations a day should expect to hit it. Do not treat Phase 3 as
production-ready until this is either understood, reported and fixed upstream, or mitigated
(candidate mitigations, none implemented: report this pattern to `mudler/parakeet.cpp` with the
minimal repro and the sweep methodology above, since the numerical-near-tie theory is exactly the
kind of thing a maintainer with access to the RNN-T joint network's internals could confirm or
rule out quickly; extend the sweep to more/longer content and other `n_threads` values to check
whether ~1% holds up; if it does, consider whether a rotation/crash-recovery could detect the
failure signature live — e.g. an unusually long stretch with zero finalized words despite
non-silent input — and retry with a fresh worker rather than accepting the loss silently, though
that itself needs an audio-activity signal this codebase does not yet compute).

## The one constraint that shapes everything

**parakeet.cpp issue [#63](https://github.com/mudler/parakeet.cpp/issues/63) — open, unfixed.**
`parakeet_capi_stream_feed`/`_json` leaks memory linearly with audio fed, and `stream_free` +
`stream_begin` does **not** reclaim it — only killing the process does. The issue reports
19–41 MB **per second of audio fed**, measured on a CUDA Jetson build, and was never tested on CPU.

**Measured on this repo's own CPU build (`tools/leak_curve.py`, Phase 1 Gate A — 600s runs, both
conditions, linear regression): silence 0.076 MB/s (R²=0.69, oscillating rather than monotone),
real speech 0.085 MB/s (R²=0.87, smoother). Both roughly 0.08 MB/s — 200–500x BELOW the CUDA
number.** This is a rigorous measurement (not a spot check — two 600-second runs, R² checked),
repeatable via `tests/test_leak_curve.py`'s tripwire (shorter 90s runs asserting the same order of
magnitude). At this rate a 2-hour call leaks on the order of tens of MB, not tens of GB — the
worker-rotation machinery below is a real safety net worth keeping, but `rotate_after_sec` is sized
generously (3600s) rather than defensively, because the CPU backend plainly isn't reproducing the
severity of the upstream report. **None of this transfers to a CUDA build — which is why Gate A was
re-run on both `VmRSS` and per-process VRAM in Phase 5 rather than assuming the same headroom:**

**Gate A re-run on CUDA (Phase 5, real RTX 3090, 300s of real speech, `n_threads=4`,
`tools/leak_curve.py` now sampling per-process VRAM via `nvidia-smi --query-compute-apps` alongside
`VmRSS`): 11.95 MB/s RSS (R²=0.76) and 2.50 MB/s VRAM (R²=0.49) as raw slopes, but
`plateau_detected: true` — and the plateau is the real story.** RSS went 415 MB → ~4.37 GB by
roughly the 150s mark then stayed flat (4373–4386 MB) for the remaining 150s; VRAM went 474 MB →
1828 MB over the same first half then sat at **exactly 1828 MB** for the whole second half. That
shape — early ramp then genuine flat — is consistent with one-time buffer-pool/workspace allocation
sized to the largest shapes seen plus CUDA context and graph-capture overhead, and is
*structurally* different from the CPU backend's near-fully-linear curve (speech, R²=0.87, no
plateau). So: real, moderately strong evidence that #63's per-audio-second leak either does not
manifest the same way on CUDA or is too small to separate from ramp-up in a 300s window — but
**not a settled conclusion.** A 600s run (matching the CPU methodology) is needed to show the
plateau holds over hours rather than minutes before trusting long CUDA calls with no rotation
safety net, and the raw CSV from this run was never promoted into the repo (see Phase 5 below).

Given that, the honest invariant this codebase is built on — not "one immortal `parakeet_stream`
per call" — is:

```
one phone call
  = one gRPC Transcribe RPC
  = one logical ASR session
  = an ordered chain of parakeet_stream GENERATIONS, exactly one live at a time
    (two only during a brief, deliberate overlap during rotation)
```

Rotation is cheap in quality terms: `att_context` gives only ~4.5s (120M model) of encoder left
context, and the library already resets the RNN-T decoder LSTM at every `<EOU>` by design — there
is no long-horizon "conversation memory" in a `parakeet_stream` to lose. See the full design
rationale (overlapped dual-feed, seam dedup, rotation triggers) in the implementation plan this
was built from: `~/.claude/plans/write-a-service-that-tranquil-book.md` on the machine this was
designed on — reproduced in condensed form below since that path won't exist on every checkout.

## Architecture

```
telephony app (separate repo)
  RTP/SIP -> jitter buffer -> G.711 mu-law/A-law, 8kHz
  live_stt.client.telephony : LUT decode -> soxr resample -> int16 16kHz mono   <- SHIPPED FROM HERE
  live_stt.client.asr_client: grpc.aio Transcribe(stream)
        |  gRPC / HTTP2, direct on home-net -- NOT through Traefik (see "Ops notes")
        v
+------------------- container: live-stt --------------------------+
| PID 1  live_stt/server.py -- grpc.aio, one event loop            |
|   grpc_health.v1  +  reflection  +  GetServerInfo                |
|   admission.py     asyncio.Semaphore(LSTT_MAX_CONCURRENT_CALLS)  |  <- Phase 2/3, not built yet
|   pool/supervisor.py   warm spares + 1 reserved slot             |  <- Phase 2/3, not built yet
|                                                                   |
|   servicer.Transcribe()      <- one coroutine per call           |  <- currently UNIMPLEMENTED
|     CallSession               <- coroutine-local, NOT in a       |  <- Phase 2/3, not built yet
|       active/incoming WorkerHandle   registry -- no session_id   |
|                                                                   |
|  == socketpair(AF_UNIX) on fd 3, u32-len frames, int16 audio ==  |
|                                                                   |
|   worker (C++)   one process == one call GENERATION              |
|     main.cpp   pk::set_num_threads(N); frame loop                |
|     Session { parakeet_ctx* ctx_; parakeet_stream* stream_; }    |
|       stream_begin_lang() called ONCE, never re-begun            |
|       reports rss_kb + fed_samples on every RESULT/FINAL frame   |
|                                                                   |
|   ./models/*.gguf  mounted read-only, never baked into the image |
+--------------------------------------------------------------------+
```

Where the streaming state lives (one arrow per level, no fan-out, so the invariant above is
literally readable in the code):

```
StreamingASRServicer.Transcribe()   live_stt/servicer.py     (currently a stub -- see below)
  -> CallSession                    live_stt/session.py      (Phase 2/3, not built yet)
       -> WorkerHandle active       live_stt/worker.py        (Phase 2/3, not built yet)
            -> worker process
                 -> Session         worker/session.hpp
                      |- parakeet_ctx*    ctx_
                      \- parakeet_stream* stream_
```

`worker/session.hpp`'s `Session` is the actual bottom of that chain today, and it enforces the
anti-issue-#13 invariant ("never call stream_begin twice") by construction: `stream_` is set once
in `configure()` and there is no loop anywhere near it.

## What's actually been implemented (read this before assuming a phase is done)

- **Phase 0 (proven end-to-end):** the C++ worker builds, loads the 120M EOU model, runs a real
  streaming session over real speech, produces a sensible multi-word transcript, and exits
  cleanly. `tests/test_capi_smoke.py` encodes this as a repeatable, real-binary integration test
  (6/6 passing as of this writing). The gRPC server, health/reflection services, and
  `GetServerInfo` are real and working.
- **Phase 1 (all three gates run for real, see "Phase 1 measurements" below):** the leak curve
  (both conditions, 600s each), the thread sweep (n_threads 1-6 on this 6-core host), and the
  telephony-band WER penalty (one NOTSOFAR-1 meeting, three arms). All three have permanent
  regression tests (`tests/test_leak_curve.py`, `tests/test_telephony_band.py`) and standalone
  re-runnable tools (`tools/leak_curve.py`, `tools/thread_sweep.py`, `tools/telephony_band_wer.py`).
- **Phase 2 (proven end-to-end, real gRPC client through a real worker and model — see
  `scripts/e2e_grpc_smoke.py`):** `live_stt/worker.py` (the production `WorkerHandle`, asyncio
  streams over the same socketpair IPC, the `pass_fds`-plus-`preexec_fn` fix baked in),
  `live_stt/session.py` (`CallSession`: `start`/`feed_audio`/`finalize`/`close`, chunk coalescing
  to `model_chunk_ms` — verified by feeding 20ms client frames against a 160ms model chunk and
  confirming `audio_offset_sec` only advances once a full chunk is actually fed), and
  `servicer.Transcribe` wired to it for real, including config validation (encoding, sample rate,
  unknown model), half-close → `finalize()` → `Final`, and a minimal immediate-reject
  `RESOURCE_EXHAUSTED` admission counter (NOT the full reserve/gate/trailers design in "Concurrency
  and capacity" below — that's still Phase 3). `tests/fakes/fake_worker_main.py` is a real
  subprocess speaking the real IPC protocol, driven by env vars (crash/abort/hang/leak/rtf/words),
  making `tests/test_session.py` and `tests/test_servicer.py` (a real `grpc.aio` server on a
  loopback port) fast and offline while still exercising real process/fd/signal behavior. No
  rotation yet (Phase 3): one `WorkerHandle` lives for the whole call.
- **Phase 4 (proven end-to-end via a real `docker compose up` against the real model, active call
  mid-drain included):** `live_stt/metrics.py` (`prometheus_client`, exposed at `GET /metrics`),
  `live_stt/redaction.py` (the two-switch `LSTT_TRANSCRIPT_LOG`/`LSTT_AUDIO_DUMP` design, validated
  at startup — refuses to start rather than silently downgrading), `live_stt/state.py`
  (`ServerState`: the one shared object between `server.py`/`servicer.py`/`admin_http.py` — flags
  and the `WorkerBudget`, deliberately NOT a session registry), `live_stt/admin_http.py`
  (`/api/health` now capacity- and draining-aware, `/api/stats`, `/metrics`), and a real SIGTERM
  handler in `server.py` that flips gRPC health to `NOT_SERVING` and `state.draining = True`
  **immediately**, before `grpc.aio`'s own drain grace period even starts. Verified manually: with
  one call in flight, SIGTERM makes `/api/health` report `"draining"` and `/api/stats` report
  `active_calls: 1` right away, a *second* call attempted during that window gets
  `UNAVAILABLE`, and the *original* in-flight call keeps running and reaches a normal `Final` —
  confirmed via the lifecycle log line, which also confirms redaction is doing its job by showing
  `chars=380 words=75` with **no transcript text**, the default (`off`) mode. `docker-compose.yml`
  built and run for real (`docker compose up -d --build`) — not just `docker build`. Along the
  way, running real load in a container (not just natively) surfaced a genuine grpc-core
  fork-safety crash affecting every worker spawn in the service, not just tests — see
  "Concurrency and capacity" below for the finding and the `GRPC_POLL_STRATEGY=poll` fix.
  `docker-compose.gpu.yml` now exists (Phase 5) as an override layered over `docker-compose.yml`,
  referencing the real `runtime-cuda` target.
- **Phase 5 (CUDA build chain, real-GPU transcription, Gate A on CUDA, and the nemotron path all
  verified for real on 10.100.0.50 — see "Ops notes" for the three build bugs found doing it):**
  `docker build --target runtime-cuda -t live-stt:latest-cuda .` succeeds cleanly from scratch on
  both the driverless dev host and the GPU box, after fixing a missed `libggml-cuda.so*` copy, a
  missing `CUDA::cuda_driver`/`${GGML_CUDA_LIB}` link, and a non-transitive-RUNPATH runtime
  resolution failure (all three detailed in "Ops notes"). Real transcription confirmed on the actual
  RTX 3090 via `docker run --gpus all`, not merely a build success: the worker logged
  `ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24123 MiB): Device 0: NVIDIA GeForce RTX 3090,
  compute capability 8.6` and `[parakeet] pk::Backend using device: CUDA0`, and produced a full
  correct transcript over 20s of the real speech fixture with the real
  `realtime_eou_120m-v1-q8_0.gguf`. **Gate A re-run on CUDA** (300s, real speech, `n_threads=4`) —
  the explicitly-open Phase 1 question of whether #63 leaks host RAM or VRAM on CUDA — found an
  early ramp then a genuine plateau on *both* (RSS flat at ~4.37–4.39 GB, VRAM flat at exactly 1828
  MB, `plateau_detected: true`); numbers and the not-yet-settled caveat are in "The one constraint
  that shapes everything" above. **The nemotron multilingual path is proven end-to-end on the real
  GPU:** real `nemotron-3.5-asr-streaming-0.6b-q8_0.gguf` (fetched via `scripts/fetch_model.sh`,
  sha256 `ba2f13ec…f7a99f1`), configured with `language="en-US"` so the `stream_begin_lang` path is
  exercised (the 120M smoke test only covers plain `stream_begin`), fed the same fixture at
  nemotron's baked-in 320ms chunks, producing a real full transcript — lower quality than the 120M on
  this fixture as expected for a different model ("i need happy to kind of dot straight in" vs the
  120M's correct "i'd be happy to kind of dive straight in") — and **zero EOU events across the
  entire run**, confirming for real the "Model choice" table's claim that nemotron's special tokens
  are language tags, `eou_id_` stays -1, and turn detection must not be built on it. (The documented
  `<en-US>` tag-leak quirk was simply not exercised by this audio window — not a contradiction of
  it.) **VRAM-aware admission's read path verified against the real driver:**
  `live_stt.gpu.free_vram_mb()` inside a `--gpus all` container returned `17655`, exactly matching a
  concurrent host-side `nvidia-smi --query-gpu=memory.free` — so the exact call `servicer.py` makes
  before admission reads real, correct data in the real container runtime, which the offline
  `tests/test_gpu.py` (which only proves the no-`nvidia-smi` → `None` path) cannot show. **NOT yet
  done / NOT verified:** the **rejection** branch was deliberately never exercised — 10.100.0.50 is
  a shared box with LocalAI on the same card, and starving VRAM below the threshold to trigger it
  risks disrupting that tenant, so a scope decision, not an oversight; treat "the reject path is
  exactly right under real contention" as unverified. `vram_per_worker_mb=3000` /
  `vram_reserve_mb=2000` are **still uncalibrated guesses** — nothing measured today isolates a
  confident steady-state per-worker VRAM figure (Gate A's 1828 MB total-process growth is at least
  the right ballpark, but wasn't designed to answer that). The Gate A CUDA run was interactive
  (output to `/tmp/gate_a_cuda.log` on that box) and has **not** been promoted to a committed CSV
  artifact or a `tests/test_leak_curve.py`-style permanent pin; a 600s re-run to match the CPU
  methodology is still owed. `ggml_backend_cuda_graph_compute: CUDA graph warmup complete` was
  observed logging **once per ~160ms chunk fed** rather than capturing once and reusing — exactly
  the hazard the design plan flagged for `GGML_CUDA_GRAPHS` with variable-shaped streaming inputs.
  Recorded as an observation worth chasing (possible RTF/latency cost, **not measured**, not a proven
  problem); the documented escape hatch `LSTT_CUDA_GRAPHS=0` → `GGML_CUDA_DISABLE_GRAPHS=1` is
  **not implemented in code yet**. The VAD for synthesizing turn boundaries on the no-`<EOU>` model
  is also not built. **The full stack (not just the worker binary) was also run for real on CUDA:**
  `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d` on 10.100.0.50 came up
  healthy with `backend: cuda` in `/api/health`; a real `scripts/e2e_grpc_smoke.py` run against it
  (gRPC client → real `CallSession` → real worker → real CUDA model, not the isolated-worker probe
  above) produced correct word-by-word deltas with timestamps and a normal `Final`
  (`worker_generations: 1`); and `docker stop` sent a real SIGTERM that drained cleanly (exit code
  0, the same `stt.server: SIGTERM received, draining` log line as the CPU path). Also: found and
  fixed a **real capacity bug** while looking at the Gate A numbers — `docker-compose.gpu.yml`'s
  `mem_limit` was `4g`, but a single worker's measured RSS (above) already plateaus around ~4.4GB
  on its own, and nothing in `live_stt/worker.py`'s `preexec_fn` bounds a worker's RSS at the
  process level (only `RLIMIT_CORE=0` is set, no `RLIMIT_AS`) — so with `max_workers` = 3 here, the
  container-wide `mem_limit` was already below what a *single* worker alone needs, let alone three.
  Raised to `20g` (~3 × 4.4GB + front-door overhead + margin); see that file's comment for the full
  arithmetic and caveats (one 300s run, not a multi-hour steady-state; concurrent-worker contention
  untested; the host's actual free-RAM headroom against its other 60+ tenants was **not**
  re-verified in this pass — an attempted `free -h` over SSH hung on a stuck forwarded-agent socket
  partway through this work and was not retried once real GPU-box access was lost).
- **Docker:** `Dockerfile` has all targets (`parakeet-build`, `worker-build`, `runtime`,
  `test-unit`, `test-integration`, `test-worker`). `test-unit`, `runtime`, and the full
  `docker-compose.yml` stack have all been built and run for real — `runtime`'s worker binary was
  run via `docker exec` against a real volume-mounted model inside the actual container (not just
  natively), confirming the `$ORIGIN` rpath resolves the ggml `.so`s correctly in that environment.
  `test-integration` is written but not yet built+run in a container — verify before trusting it
  blindly.
- **Batch ASR over HTTP (`live_stt/transcribe_http.py`) — `POST /v1/audio/transcriptions`,
  wired into `admin_http.py`'s `ThreadingHTTPServer`, real subprocess-level tests passing, not yet
  run against the real worker binary/model.** Unlike diarization (a genuinely separate, offline-only
  torch engine), this reuses the REAL production ASR path: `live_stt/session.py`'s `CallSession`
  over a real spawned `WorkerHandle` -- the exact same code `servicer.Transcribe` drives for a gRPC
  call, with one HTTP request treated as one short-lived "call" admitted through the SAME shared
  `WorkerBudget` a gRPC call uses. **Found and fixed a real concurrency bug making this safe**:
  `WorkerBudget` was documented and built as lock-free specifically because only the single-threaded
  grpc.aio event loop ever touched it; sharing it with `admin_http.py`'s per-request OS threads broke
  that argument outright (`active_calls += 1` is not atomic across real threads even under the GIL).
  Fixed by adding one `threading.Lock` around every mutating method in `live_stt/admission.py` --
  cheap (called a handful of times per call, never in a hot loop), and now this endpoint cannot spawn
  worker processes past what the box was actually sized for, independent of concurrent gRPC load.
  Long uploaded files even get `CallSession`'s normal worker-rotation safety net for free, for the
  same reason. **Request/response contract confirmed against the actual house consumer, not
  guessed**: `my-meeting-notes/app/routers/live_caption.py`'s `channel_worker_transcriptions` (the
  "reinstated stateless per-chunk POST backend" for a deployment with no realtime pipeline model) --
  multipart `file`/`model`/`stream`/`language`, and on `stream=true` (which that client always sends)
  a Server-Sent-Events response where only `{"type": "transcript.text.done", "text": ...}` is read
  and a literal `data: [DONE]` line ends it. Implemented as ONE such event carrying the full
  transcript after the whole upload is processed, not genuine incremental streaming (no
  `transcript.text.delta` mid-request) -- correct for that consumer, which never reads deltas anyway,
  but not something to build a live partial-caption UI on top of. `stream` unset/`false` returns
  OpenAI-Whisper-shaped JSON instead (`{"text": ...}`, or `response_format=verbose_json` for
  `{task, language, duration, text, words}`). Only 16kHz mono 16-bit WAV is accepted, same
  restriction `servicer.Transcribe` already enforces on the gRPC path, kept consistent rather than
  adding a resampling dependency here. Multipart parsing was extracted from `diarize_http.py` into a
  shared `live_stt/multipart.py` (nothing about it was diarization-specific) with a re-export so
  existing call sites/tests were untouched. **What's proven:** 22 tests (`tests/test_transcribe_http.py`)
  including several that go through the REAL `CallSession`/`WorkerHandle`/subprocess path against
  `tests/fakes/fake_worker_main.py` (a real subprocess speaking the real IPC protocol, same pattern
  `tests/test_session.py` already uses -- NOT the real C++ binary or a real model), and a real
  socket-level smoke test of both the `stream=true` SSE path and the plain `verbose_json` path
  against a real running `admin_http` server, producing the exact expected wire shapes. Also
  re-verified the existing diarization endpoint still routes correctly (a 503 with a clear message,
  not a hang or a 404) after the multipart refactor. **Since updated: run for real against the real
  worker binary and a real GGUF model** during the 10.100.0.50 GPU deploy (see the diarization
  entry below and the "GPU deploy" note) -- a real gRPC `Transcribe` call against the real
  `realtime_eou_120m-v1` model on CUDA produced a correct transcript over real NOTSOFAR-1 meeting
  audio (via `live_stt.client.asr_client.ASRClient`, not this HTTP endpoint directly, but exercising
  the identical `CallSession`/`WorkerHandle` code this endpoint calls into). The HTTP endpoint
  itself specifically (`/v1/audio/transcriptions`) was still not hit with a real request against the
  real worker in that pass -- only the gRPC path was at the time. **Since closed**: the actual
  redeployed 10.100.0.50 production container was hit with real `curl` multipart POSTs to this exact
  endpoint, both the plain JSON path and the `stream=true` SSE path, each producing the correct full
  transcript of a real 358s recording via the real worker/model on CUDA -- see the "Deploy status"
  paragraph in the diarization entry below. **What's still NOT proven:** never hit by an actual
  `httpx`-generated request from a real my-meeting-notes checkout (only hand-built `curl`/`urllib`
  requests so far).
- **Post-call speaker diarization (`live_stt/diarization.py`, `live_stt/diarize_http.py`,
  `tools/diarize_call.py`) — interface, HTTP endpoint, and pure mapping logic implemented,
  unit-tested, AND now run for real end-to-end against the real gated model.**
  Wraps `pyannote/speaker-diarization-community-1` (confirmed via its model card:
  `Pipeline.from_pretrained(model, token=...)`, called as `pipeline("audio.wav")` — a
  complete-clip-in-one-pass API, no incremental feed, unlike `parakeet_capi_stream_feed`). That
  mismatch is why this is batch-only and runs *after* a call ends against a recorded WAV, never
  inline in `Transcribe()` — and today that WAV has to come from somewhere out-of-band, since the
  audio-dump ring buffer this would naturally consume from doesn't exist yet (see the very next
  bullet). Deliberately **not** mapped to pyannote's native `Annotation`/RTTM shape: this house
  already has one diarization consumer, `my-meeting-notes/app/services/diarize.py` (an HTTP client
  against a LocalAI-compatible `/v1/audio/diarization` endpoint returning
  `{num_speakers, segments, speakers}` JSON with per-segment `text`), and `live_stt/models.py`
  already cites that file as prior art for the `<en-US>`-tag-stripping regex — so
  `annotation_to_house_json`/`assign_text` map pyannote's `itertracks(yield_label=True)` output into
  that exact same JSON shape, with segment `text` filled in by midpoint-overlap against the call's
  own ASR word timestamps (`asr_pb2.Word`) rather than a single model producing both, since here
  diarization (pyannote) and transcription (parakeet.cpp) are two separate engines. New `Settings`
  fields: `diarization_model`, `diarization_hf_token` (the model is gated CC-BY-4.0, kept as its own
  field so a logged model id never leaks it), `diarization_num_speakers` (originally defaulted to 2 —
  most calls through this service are one-on-one telephony, and pyannote's clustering does measurably
  better given the true count than guessing). **Since corrected — that default was itself the bug.**
  A real experiment (`tools/speaker_count_experiment.py`, results in
  `tools/speaker_count_experiment_results.json`) ran 6 configs of pyannote's actual installed
  `speaker-diarization-community-1` pipeline against a real NOTSOFAR-1 meeting with a KNOWN true
  count — `MTG_32063` (Beth/Linda/Rachel, 3 speakers, 366s, no 2-speaker meeting exists anywhere in
  this eval set) — scored against ground truth with the same frame-purity methodology as the earlier
  MTG_32089 run. `num_speakers=2` (the old hardcoded default, deliberately WRONG for this 3-speaker
  file) scored **worst of all six configs** (0.675 frame agreement, vs. 0.729 for either no hint at
  all or the exact correct hint of 3) and collapsed one real speaker's cluster purity to **0.396**
  (Beth's speech ends up attributed to the wrong name more often than not). Reading pyannote's
  installed source directly (`pyannote/audio/pipelines/clustering.py`) also confirmed
  `VBxClustering.expects_num_clusters = False` — the actual algorithm this registered model uses
  already auto-estimates the speaker count and only forces a re-cluster via `KMeans` when that
  estimate falls **outside** an explicit `[min_speakers, max_speakers]` band. Measured for real:
  `min_speakers=1, max_speakers=5` (a band bracketing the true count) produced output
  **byte-identical** to passing no hint at all — proving the band is a genuine no-op when already
  correct, not merely a theoretical claim from the docs. So: `diarization_num_speakers` now defaults
  to `None` (do not reintroduce a hardcoded exact default), and two new fields —
  `diarization_min_speakers` (default `1`) / `diarization_max_speakers` (default `6`) — carry the
  bound instead, wired through `live_stt/diarization.py::diarize_file` (num_speakers, when set, still
  takes priority and min/max are skipped entirely, matching pyannote's own contract), the
  `min_speakers`/`max_speakers` multipart fields on `POST /v1/audio/diarization`
  (`live_stt/diarize_http.py`), and `tools/diarize_call.py --min-speakers`/`--max-speakers`. An exact
  `num_speakers=` hint remains supported and is still the right choice — but only when the caller
  actually asserts a true count for that specific call, not as a blanket default. Caveat carried
  forward in the new fields' own docstrings: this is one meeting, one true-count value (3); the
  qualitative conclusion (wrong exact default is worse than no hint; a correct-or-bracketing band is
  a safe no-op) is real, but the specific band defaults `(1, 6)` are not independently tuned beyond
  it. 15 new/updated tests cover the priority ordering (`tests/test_diarization.py`,
  `tests/test_diarize_http.py`). `pyannote.audio`/`torch`/`torchaudio` live in a separate
  `requirements-diarization.txt`, deliberately excluded from `requirements.txt` — heavy dependencies
  for an opt-in offline tool, not something every deployment of the always-on `grpc.aio` server
  should pay for. `live_stt/diarize_http.py` wires `POST /v1/audio/diarization` into
  `admin_http.py`'s existing `ThreadingHTTPServer` (admin_host/admin_port, not a new server, not
  the gRPC path) — path and multipart fields (`file`/`model`/`include_text`/`response_format`)
  deliberately match `my-meeting-notes/app/services/diarize.py`'s client exactly, so that existing
  client can point at a live-stt instance with zero changes on its side. Two extension fields not
  in that client today, `words` and `num_speakers`, exist because — unlike that client's other
  backends — diarization (pyannote) and transcription (parakeet.cpp) are separate engines here, so
  per-segment `text` can only be filled if the caller supplies the call's own ASR word timestamps;
  `include_text=true` with no `words` field correctly comes back as empty-text segments, which the
  my-meeting-notes client already treats as `DiarizationError("...ignored include_text=true...")` —
  an honest, correctly-typed failure, not a silent wrong answer, but a real caller wanting text
  through this endpoint MUST also pass `words`. Since Python 3.13 removed `cgi.FieldStorage` (this
  host runs 3.14, same reason `live_stt/client/telephony.py` avoids `audioop`), multipart parsing
  goes through a documented `email`-module trick (wrap the raw body as a synthetic MIME message
  using the client's own Content-Type/boundary, let `email` split it) — verified binary-safe against
  a synthetic 1KB payload covering all 256 byte values before relying on it, and separately verified
  over a real socket (a real `urllib` multipart POST against a real running `admin_http` server
  correctly routed to the handler and returned a real 503 for the real missing-pyannote-dependency
  case, not a 404 or a crash). **What's proven:** the mapping/merge logic (13 tests,
  `tests/test_diarization.py`) against a fake `itertracks`-shaped stand-in, both label conventions
  pyannote's docs show (bare `Annotation` and the 4.x `.speaker_diarization`-wrapper output), the
  HTTP request handler (11 tests, `tests/test_diarize_http.py`, pure-function-level plus one live
  socket smoke test as above), the missing-dependency and missing-token error paths (forced via
  `sys.modules` injection rather than relying on the venv's actual state — see the real-run gotcha
  below), and that the CLI (`tools/diarize_call.py`) exits cleanly with a readable message on both.

  **Real end-to-end run, done for real (not simulated), against NOTSOFAR-1's `MTG_32089`** — the
  same meeting Gate C already used (`/data/vmfs/main01a_shared/test-data/NOTSOFAR-1/eval_set/
  240629.1_eval_small_with_GT/MTG/MTG_32089`), specifically `sc_meetup_0/ch0.wav` (16kHz mono,
  358s, 5 real participants: Sarah/Donald/Ron/Beth/Rachel) plus its `gt_transcription.json`, which
  conveniently has real per-speaker ground truth AND real word-level timestamps (1151 words) —
  used the latter as a stand-in for "the call's own ASR word list" without needing the C++ worker
  at all. `requirements-diarization.txt` installed clean into this repo's venv (torch 2.13.0,
  pyannote.audio 4.0.7, confirming the `>=4.0.0` floor pin). HF token (real, accepted-terms account)
  stored at `~/.secrets/huggingface.env` as `LSTT_DIARIZATION_HF_TOKEN`, sourced from `.zshenv` —
  same convention as `BAMBOO_TOKEN` in the global CLAUDE.md, deliberately not typed inline anywhere.
  **CLI path** (`tools/diarize_call.py --num-speakers 5`): real pyannote inference, **5/5 speakers
  correctly counted**, 130 segments, 312.8s wall time on this 6-core CPU-only dev host (~447% CPU,
  no GPU) — call this roughly real-time-ish for a ~6-minute meeting on CPU, not fast, and NOT yet
  measured on the actual deployment box or on CUDA. Word-timestamp merge worked on real (not
  synthetic) data: 96/130 segments got real, correctly-attached transcript text (spot-checked, e.g.
  segment 3 = `"so uh rachel you're here just to like yes give us a rundown..."`, the real words in
  the real time range). **Scored against real ground truth** with a simple 100ms-frame purity metric
  (not a real DER — no optimal/Hungarian assignment, no miss/false-alarm penalty, sanity-check-grade
  only): the 5 predicted clusters mapped **cleanly and bijectively** to the 5 real speakers (no
  cluster split across two identities as its dominant match), per-cluster purity 0.73–0.86, overall
  frame-level agreement **0.813** across 288.1s of overlapping scored audio. **HTTP path**: the exact
  same audio+words sent as a real multipart POST over a real TCP socket to a real running
  `admin_http` server → **HTTP 200 in 361.7s**, and the returned JSON scored **identically** (0.813)
  to the CLI path, confirming the two code paths agree byte-for-byte in outcome, not just in shape.
  **A real gotcha this run surfaced**: two unit tests were silently depending on ambient
  environment state that stopped being true the moment the real dependency and real token existed
  on this dev host — `test_missing_dependency_raises_diarization_error` assumed pyannote.audio was
  actually absent (broke the instant it got installed for this run) and `test_diarization_defaults`
  assumed `LSTT_DIARIZATION_HF_TOKEN` was unset (broke the instant `.zshenv` started sourcing the
  real one) — `Settings(_env_file=None)` only skips the `.env` FILE, not real process env vars, and
  `tests/conftest.py`'s offline-safety fixture cleared `LSTT_MODEL_PATH`/`LSTT_ALLOW_PII` but not
  this new var. Fixed by forcing the import failure via `sys.modules["pyannote.audio"] = None`
  (asserts the code path, not the venv's current state) and adding
  `monkeypatch.delenv("LSTT_DIARIZATION_HF_TOKEN")` to that same fixture — the same class of bug the
  fixture already exists to prevent, just not yet extended to this field.

  **GPU support added (`Settings.diarization_device`, "cpu" default | "cuda") and measured for real
  on 10.100.0.50's actual RTX 3090** — not simulated, not assumed from the ASR worker's separate CUDA
  numbers. `load_pipeline` moves the pipeline with `pipeline.to(torch.device("cuda"))`, checking
  `torch.cuda.is_available()` first and failing loudly (a clear `DiarizationError`) rather than
  letting a missing GPU surface as a confusing failure deep inside pyannote's first forward pass —
  this is independent of the ASR worker's own `backend` setting, since diarization runs as ordinary
  Python/torch in this process, never in the C++ worker. **Deployment note: this was validated via a
  standalone venv on 10.100.0.50 (`~/live-stt-diarize-test`, python3.14-venv installed via
  `sudo apt-get install`, `requirements-diarization.txt` installed fresh against the real CUDA
  driver there), NOT by rebuilding/redeploying the actual running `live-stt` Docker container** (the
  one `docker ps` shows healthy on that box today, per the user's note that its ASR backend is
  currently configured `cpu` there too) — wiring GPU diarization into that container's own image and
  compose file is separate, not-yet-done work. Same exact file (`MTG_32089/sc_meetup_0/ch0.wav`,
  already reachable at the same path on 10.100.0.50 too — `main01a_shared` is genuinely shared
  network storage, no copy needed), same `words.json`, same `--num-speakers 5`, run four ways for a
  clean CPU-vs-GPU, CLI-vs-HTTP comparison:

  | path | device | wall time | speakers | segments | accuracy vs. ground truth |
  |---|---|---|---|---|---|
  | CLI | cpu (dev host, 6-core) | 312.8s | 5/5 | 130 | 0.813 frame agreement |
  | CLI | cuda (10.100.0.50, RTX 3090) | **16.5s** | 5/5 | 130 | 0.813 (identical) |
  | HTTP | cpu (dev host) | 361.7s | 5/5 | 130 | 0.813 (identical) |
  | HTTP | cuda (10.100.0.50) | **10.8s** | 5/5 | 130 | 0.813 (identical) |

  **~19x wall-time speedup, zero accuracy difference** — segment boundaries matched CPU output to
  the float (max start-time delta across all 130 segments: 0.0s), despite pyannote disabling TF32 on
  CUDA specifically for reproducibility (a real warning seen in this run's own logs:
  `TensorFloat-32 (TF32) has been disabled as it might lead to reproducibility issues`). This turns
  post-call diarization from "roughly as long as the call itself" (CPU, the caveat given right after
  the CPU timing question was first asked) into a genuinely fast background step on hardware this
  house already owns. **What's still NOT proven:** this was a 5-party conference meeting run with
  `--num-speakers 5` explicitly, not the 2-party telephony call `diarization_num_speakers`'s default
  (2) actually targets — the default path itself is untested against real audio; the HTTP request
  was a hand-built multipart POST matching my-meeting-notes' client's contract, not that client's
  actual code hitting this endpoint; CPU-only timing on the 6-core dev host is not a production
  capacity number, the same caveat Gate B/C's numbers already carry elsewhere in this file; GPU VRAM
  used by pyannote itself was not isolated/measured (10.100.0.50 is the same shared card
  `vram_per_worker_mb`/`vram_reserve_mb` already budget around for the ASR worker — a real GPU
  diarization deployment there would need its own VRAM accounting, not proven here). (The venv vs.
  container gap noted here originally is now closed -- see the next paragraph.)

  **Real container image built and verified for real GPU deployment (still not yet cut over in
  production as of this writing).** New Dockerfile stage `runtime-cuda-diarize` (extends
  `runtime-cuda`, adds `requirements-diarization.txt`; `build.sh --cuda --diarize` builds it, tags
  get a `-cuda-diarize` suffix). **Found a real, container-specific bug the venv testing above could
  not have caught**: pyannote.audio 4.x decodes audio via `torchcodec`, which `dlopen`s
  `libavutil`/`libavcodec`/etc at import time rather than linking them at build time --
  `runtime-cuda`'s minimal base (`python3.12`/`python3-pip`/`libgomp1` only) has none of that, so the
  first real container run failed with `OSError: libavutil.so.61: cannot open shared object file`
  (repeated for every ffmpeg ABI version 4-9 torchcodec tried). Every dev machine this was built on
  before this container already had `ffmpeg` installed for unrelated reasons, which is exactly how
  this stayed invisible until a real container build+run. Fixed by adding `ffmpeg` via `apt-get` in
  the new stage. Also: `HF_HOME` is set to `/app/data/hf-cache`, inside the already-mounted,
  already-writable `live-stt-data:/app/data` volume -- the gated model then survives container
  restarts using infrastructure that already exists, rather than a container-local cache that
  re-downloads it (burning the token's rate limit) every time. **After the ffmpeg fix, verified for
  real on 10.100.0.50, in the actual container (not a venv), with `--gpus all`**: real gRPC ASR
  transcript over CUDA against real NOTSOFAR-1 meeting audio (via `ASRClient`, exercising the same
  `CallSession`/`WorkerHandle` code `servicer.Transcribe` and the `/v1/audio/transcriptions` HTTP
  endpoint both call into); real pyannote diarization over CUDA via both the direct `diarize_file()`
  call and a real `curl` multipart POST to `/v1/audio/diarization` on the container's actual admin
  port -- 5/5 speakers, 130 segments, matching every prior CPU and venv-GPU run exactly; and the
  pyannote model persisting for real to the host path
  (`/data/docker-infra-data-vol-ssd/live-stt-data/hf-cache/hub/models--pyannote--speaker-diarization-community-1/`).
  **Deploy status: DONE, cut over for real, verified against the actual redeployed production
  container** (this was blocked mid-edit by a stuck forwarded-SSH-agent socket to that host --
  the same class of issue Phase 5's `free -h` attempt hit earlier in this file -- and finished once
  that was reconnected; not anything wrong with the image or the plan). `ai.yml`'s live-stt service:
  `image:` swapped to `registry.shifamily.com/homestack/live-stt:latest-cuda-diarize` (built and
  sitting locally on 10.100.0.50, never pushed -- no registry credentials configured on that host,
  and none needed since compose finds the matching local tag without pulling), `environment:` gained
  `LSTT_MAX_CONCURRENT_CALLS=2` alongside the existing `LSTT_RESERVE_SLOTS=1` (`ai.env`'s plain `=20`
  is the CPU-path number). `ai.env` already had the GPU toggle uncommented and the diarization
  token added from the earlier pass. Deployed with `./homestack ai up -d live-stt` (recreated only
  that one service, no other stack service touched). **Verified against the real, running,
  redeployed production container** (not a side-channel container, not a venv): `/api/health` and
  `/api/stats` on the real exposed admin port (4031) report `backend: cuda`,
  `max_concurrent_calls: 2`, `max_workers: 3`; a real gRPC `Transcribe` call over the real exposed
  gRPC port (4030) against the full NOTSOFAR-1 meeting audio produced the same correct transcript as
  every earlier test; a real `curl` multipart POST to `/v1/audio/diarization` on port 4031 returned
  5/5 speakers and 130 segments in ~13.9s, matching every prior run exactly; and real `curl` POSTs to
  `/v1/audio/transcriptions` — both the plain JSON path and the `stream=true` SSE path — each
  produced the correct full transcript of the entire 358s recording, closing the one gap this
  entry's own "Batch ASR over HTTP" counterpart still listed as unverified (that endpoint against a
  real worker/model). Container has been stable and healthy for several minutes post-deploy with no
  restarts.
- **Diarization VRAM admission + GPU/diarization visibility in the admin dashboard
  (`live_stt/gpu.py`, `live_stt/diarize_sessions.py`, `live_stt/diarize_http.py`,
  `live_stt/admin_http.py`) — unit-tested for real, not yet redeployed to 10.100.0.50.**
  Prompted by a real measurement: `nvidia-smi --query-compute-apps` against the actual redeployed
  production container (see the "Deploy status" paragraph above) found **12,312 MiB used, isolated
  to the live-stt process's own PID**, after a single diarization request over the ~6-minute
  NOTSOFAR-1 meeting — baseline was 41 MiB. A second back-to-back request on the same file used
  essentially the same VRAM (12,320 MiB) and was *faster* (8.8s vs 13.7s), not slower or larger:
  the signature of PyTorch's CUDA caching allocator sizing itself once to the batched
  sliding-window peak for that file and reusing the pool, not a leak. The pyannote model itself is
  tens of MB (confirmed earlier: the pre-warmed HF cache is ~32MB) — the 12GB is allocator/activation
  overhead, not model weights. Caveat carried into the new setting's own docstring: measured on ONE
  358s file: VRAM plausibly scales with audio duration (bigger batched windows for longer
  recordings), untested across a range of durations.

  `live_stt.gpu` gained `total_vram_mb()`/`used_vram_mb()`/`utilization_pct()`/`snapshot()` alongside
  the existing `free_vram_mb()` (all `_query_gpu()`-backed, same None-on-unavailable contract, and
  `snapshot()` is guaranteed all-None together, never a partial mix, since a nvidia-smi failure mode
  isn't field-specific). `Settings.diarization_vram_mb` (default 13000, ~700MB margin above the one
  real measurement) is checked against `gpu.free_vram_mb()` in `diarize_http.handle_diarize_request`
  before running the pipeline, the same admission pattern `servicer.py` already uses for ASR — and
  for the same reason: a CUDA allocation failure inside pyannote/torch is not guaranteed to be a
  catchable Python exception any more than parakeet.cpp's is. Fails OPEN (admits) when
  `free_vram_mb()` returns `None` (nvidia-smi unavailable = "cannot check", never "zero free" — same
  contract the ASR path already relies on), and does nothing at all on the `"cpu"` default device
  (no VRAM to check). A new `DiarizationSessionTracker` (`live_stt/diarize_sessions.py`) — a
  thread-safe aggregate counter, explicitly NOT a session registry (same category as
  `WorkerBudget`'s own `active_calls`/`active_workers`, consistent with `live_stt/state.py`'s
  "Deliberately NOT a session registry" invariant) — now lives on `ServerState` and tracks
  active/completed/failed/VRAM-rejected diarization requests, exposed at `/api/stats` under a new
  `"diarization"` key and via two new Prometheus metrics
  (`live_stt_diarization_sessions_active`, `live_stt_diarization_requests_total{outcome}`).
  `/api/stats` also gained a `"gpu"` key (`gpu.snapshot()`) and the admin HTML dashboard got four new
  cards (GPU VRAM free/total, GPU utilization, active diarization sessions, diarization
  completed/failed/rejected-VRAM totals) plus a VRAM usage progress bar, all null-safe when no GPU
  is present (renders "N/A", hides the VRAM bar row entirely rather than showing "NaN%"/"undefined").
  **What's proven:** 17 new tests (`tests/test_gpu.py`, `tests/test_diarize_sessions.py`, new cases
  in `tests/test_diarize_http.py`, and a new `/api/stats` JSON-shape test plus a dashboard-markup
  test in `tests/test_metrics.py`) — including the VRAM-insufficient-rejects-before-touching-the-
  pipeline path, the fail-open-on-None path, and thread-safety of the tracker under concurrent
  start/finish. **What's NOT proven:** the dashboard's actual rendering (vs. just the HTML/JSON
  shape tests above) has not been eyeballed in a real browser against a real backend.

  **Duration-scaling measured for real, and a real leak-shaped (not-actually-a-leak) finding fixed.**
  Concatenated real meeting audio into synthetic 10/20/40-minute files (no natural NOTSOFAR-1
  recording runs past ~8 minutes) and measured peak VRAM against the real RTX 3090, restarting the
  container fresh before each duration so one file's plateau couldn't contaminate the next:

  | duration | peak VRAM (this process's own PID) |
  |---|---|
  | 6 min | 10,796 MiB |
  | 10 min | 11,424 MiB |
  | 20 min | 10,320 MiB |
  | 40 min | **2,328 MiB** (reproduced twice, with continuous 0.5s polling both times) |

  **VRAM does not scale up with call duration** in this tested range — 6 to 20 minutes (a 3.3x
  spread) stayed within ~10% of each other, consistent with pyannote batching sliding windows at a
  bounded size internally rather than batching "the whole file" (which would show duration-scaling).
  The 40-minute result being *lower*, not higher, is real and reproducible but its mechanism is
  NOT understood (best guess: length-aware batching inside pyannote itself, unconfirmed against its
  source). Practically: the original fear motivating this whole investigation (a long real phone
  call blowing past 24GB) is not supported by this data, though it was only tested to 40 minutes,
  not this service's full 150-minute `max_call_sec` ceiling.

  Separately, and prompted directly by the question "why doesn't it release the VRAM after the job
  finishes": confirmed the pre-existing deployed image had NO cleanup between requests at all --
  `diarize_file` now calls `gc.collect()` + `torch.cuda.empty_cache()` in a `finally` after every
  CUDA request (`live_stt/diarization.py::_release_cuda_memory`), trading some re-warm cost on the
  next request for not permanently squatting on a shared card between requests. **Verified for real
  on 10.100.0.50** (rebuilt the image, real GPU, real requests): peak VRAM during a request dropped
  back from ~10.8GB to **370-398 MiB** (bare CUDA context) within ~1s of the request completing, and
  stayed there rather than creeping back up on a second call -- and that second call was still
  *faster* than the first (9.3s vs 14.0s), not slower, meaning cuDNN's algorithm-selection cache
  (unaffected by `empty_cache()`, which only touches memory) still gives the repeat-call speedup
  with none of the idle-VRAM cost. One genuinely useful side effect of testing this: the *old*,
  not-yet-redeployed production container's own 12GB resting footprint (still running the
  pre-fix image) blocked the new VRAM gate from admitting the test container at the default 13000MB
  threshold -- a live demonstration, on the real box, of exactly the problem this fix solves.
  **Deploy status: same as the VRAM-gate/dashboard work above -- built and verified in a throwaway
  container, NOT yet redeployed to production.**
- **Diarization model registry (`live_stt/diarization_models.py`) — closes a real validation gap,
  unit-tested, not yet redeployed.** Before this, `Settings.diarization_model` was a bare string
  passed straight to `pyannote.audio.Pipeline.from_pretrained` with zero validation — unlike ASR's
  `live_stt/models.py::resolve()`, which rejects an unknown key with a clear error before ever
  touching the engine. Mirrors that pattern exactly: `DIARIZATION_MODELS: dict[str,
  DiarizationModelSpec]`, `DEFAULT_DIARIZATION_MODEL_KEY`, `resolve()` raising `KeyError` on an
  unknown key. `load_pipeline` now resolves and validates FIRST, before even attempting the
  pyannote.audio import — same "cheap check before the heavy one" ordering ASR already uses — so a
  typo'd model name fails fast regardless of whether the dependency is installed. `diarize_http.py`
  needed **zero changes** for this to produce the right HTTP status: an "unknown diarization model"
  `DiarizationError` doesn't match that handler's existing `"not installed"`/`"HF_TOKEN"`/`"Failed
  to load"` substrings, so it already fell through to the existing `else 400` branch correctly.
  `DiarizationModelSpec` carries real metadata beyond just the HF repo id: `gated` (only requires
  `LSTT_DIARIZATION_HF_TOKEN` if the specific model actually needs one — the one registered model,
  `pyannote/speaker-diarization-community-1`, does), `supports_num_speakers_hint` (only passes
  `num_speakers=` to the pipeline if the model actually accepts it), and `measured_peak_vram_mb`
  (11424 — the highest of the real 6/10/20-minute measurements above; the 40-minute result was
  reproducibly *lower*, not a worse case, so it's deliberately excluded from "peak"). That VRAM
  figure is informative metadata only, not yet wired into a per-model admission threshold —
  `Settings.diarization_vram_mb` stays one global, operator-tunable value regardless of which model
  is selected, since a per-model lookup isn't worth the complexity with only one registry entry.
  **What's proven:** 11 new tests (`tests/test_diarization_models.py` plus new cases in
  `tests/test_diarization.py`) covering unknown-key rejection (including that it happens before
  pyannote.audio is ever imported), a non-gated fake model skipping the token check, and a
  no-hint fake model never receiving `num_speakers=` even when `diarization_num_speakers` is
  configured. **What's NOT proven:** not yet redeployed to 10.100.0.50 — same status as the
  VRAM-gate/dashboard/release-fix work above, all still sitting in throwaway test containers.
- **Batch transcript request visibility on the admin dashboard (`live_stt/transcribe_sessions.py`,
  `TranscribeSessionTracker`) + a per-service supported-models matrix — unit-tested and verified
  against a real running admin server, not yet redeployed.** Closes a real visibility gap: batch
  transcription (`POST /v1/audio/transcriptions`) spawns a worker through the same `WorkerBudget`
  every gRPC `Transcribe` call uses, so `active_calls` on its own could never distinguish "a live
  call" from "a batch HTTP request" — exactly the problem `DiarizationSessionTracker`
  (`live_stt/diarize_sessions.py`) already solved for diarization, mirrored here almost exactly:
  same aggregate-counters-plus-small-live-list shape, same "deliberate, narrow exception to no
  session registry" contract, wired into `transcribe_http.py` at the same points
  `diarize_http.py` already uses (`start()`/`finish()` around the real work, plus two rejection
  counters this path has and diarization doesn't — `rejected_vram_total` AND
  `rejected_capacity_total`, since batch transcription has both a VRAM gate and a `WorkerBudget`
  capacity gate, where diarization only has the former). New Prometheus metrics
  (`live_stt_transcribe_sessions_active`, `live_stt_transcribe_requests_total{outcome}`), a new
  `/api/stats["transcribe"]` key, and matching dashboard cards + an "Active Transcript Requests"
  table (ID/elapsed/model), all direct analogues of the existing diarization ones. Separately,
  `/v1/models`' ASR entries gained `engine`/`streaming_capable` fields (already real fields on
  `ModelSpec`, just not previously exposed over HTTP), feeding a new "Supported Models by Service"
  dashboard section that answers, per service, which models it actually accepts: **Live Call
  (gRPC `Transcribe`)** — only `streaming_capable=True` models (parakeet family; the RPC rejects
  the rest with `INVALID_ARGUMENT`, see `live_stt/servicer.py`); **Batch Transcript (HTTP)** — every
  registered ASR model, parakeet and whisper alike, since that endpoint is engine-agnostic;
  **Diarization (HTTP)** — the separate `diarization_models` registry. Derived from real `/v1/models`
  data client-side, not a second hardcoded list that could drift from the actual registries.
  **What's proven:** a new `tests/test_transcribe_sessions.py` (mirrors
  `tests/test_diarize_sessions.py`'s coverage, including thread-safety under concurrent
  start/finish), extended `tests/test_transcribe_http.py` cases asserting the tracker's
  active/completed/failed/rejected counts move correctly around the real `CallSession` path, and
  extended `tests/test_metrics.py` covering the new `/api/stats` shape, an in-flight
  transcribe-request snapshot, the two new HTML element-id markers, and the new `/v1/models`
  fields — plus a real manual run against a live `serve_admin_http()` instance (not just the test
  suite) confirming `/api/stats`, `/v1/models`, and the dashboard HTML all wire together correctly
  end to end. **What's NOT proven:** the dashboard's actual rendering in a real browser (same
  long-standing caveat the original diarization dashboard cards carry); not yet redeployed
  anywhere.
- **Recently finished requests, usage only: `GET /api/requests/recent?since=<seq>`
  (`live_stt/recent_requests.py`). Unit-tested; not deployed.** Built for the separate gpu-monitor
  project, which polls every ~10s and stores one Postgres row per request to show which speech work
  kept the GPU busy. It is another **deliberate, narrow exception to "not a session registry"**, like
  the trackers above. A bounded `deque(maxlen=500)` of *finished* requests, in memory only and lost
  on restart. The poller dedups by `id` and detects restarts by `boot_id`.
  - **Response:** `{boot_id, next_seq, retention, requests: [...]}`. `requests` holds the entries
    with `seq > since`, oldest first.
  - **Each entry:** `id`, `seq`, `kind` (`stream|transcribe|tts|diarize`), `outcome`, `model`,
    `voice`, `device`, `started_at`, `finished_at`, `duration_s`, `audio_seconds`, `input_chars`,
    `words`, `transcript_chars`, `processing_s`.
  - **Privacy (non-negotiable):** entries hold **no content and no caller identity**. That means no
    transcript or TTS input text, no audio, and no client-supplied ids or metadata. `id` is server
    random hex, never derived from the gRPC `call_id`. Every string is from a closed set: `outcome`
    uses the Prometheus enums; `model` is a registry key, and an unknown, client-typed diarization
    model records `null`; `voice` is a registered voice of that model, else `"other"`; `device` is
    `cuda` or `cpu`. Everything else is a count or a duration. `ALLOWED_FIELDS` is the whole schema
    and `record()` never stores anything outside it. `record()` also swallows and logs its own
    errors, so it can never break or slow a request.
  - **What gets recorded:**
    - `stream`: once per gRPC call, every outcome. Words and chars are the same increments as
      `words_total` / `transcript_chars_total`. `processing_s` is the sum of worker feed and
      finalize round-trip time (`CallSession.processing_sec`).
    - `transcribe` and `diarize`: requests that reached the engine, plus admission rejections.
      Validation 400s are not recorded.
    - `tts`: both response paths. `audio_seconds` is generated PCM samples / sample rate.
      `processing_s` counts only synthesis time, not time spent writing to the client.
  - **Outcome caveat:** rejections use these values: `draining` and `no_capacity` (the
    `admission_rejections_total` reasons) for `stream`, and `draining` for the three HTTP kinds. So
    `outcome` is the per-kind Prometheus enum plus those values.
- **whisper.cpp, a second batch-only transcription engine (`live_stt_worker_whisper`,
  `worker/session_whisper.{hpp,cpp}`, `worker/main_whisper.cpp`) — built, linked, and verified for
  real on BOTH CPU and CUDA (the real RTX 3090), against real models and real speech; not yet
  deployed anywhere.** See this file's "Second engine: whisper.cpp" section (right after "Model
  choice") and its "GPU (CUDA) follow-up" subsection for the full writeup: why this needed a whole
  second worker binary rather than a registry entry, the real CMake/link gotchas found building both
  the CPU and CUDA variants (six total: three each), the model table, the `use_gpu` wiring, the
  ~72MB image-bloat mistake caught and fixed by actually inspecting the built image, the real
  RTX 3090 log lines confirming genuine GPU execution (not a silent CPU fallback), and the
  pre-existing HTTP-endpoint VRAM-admission gap closed as a direct consequence. What's proven: two
  real CPU models plus one real GPU-executed model transcribing real audio through the real
  binaries, the gRPC-reject/HTTP-accept gate, the rotation-disable correctness fix, the VRAM gate
  fix, all existing unit tests unaffected. What's not: a thread-count sweep, the three
  unregistered-for-real-testing smaller sizes (on either backend), GPU-specific VRAM measurement for
  this engine, and any actual deployment.
- **NVIDIA Sortformer v2.1 as a second diarization engine (Jira LS-4) — spiked, then integrated
  for real on the reporter's explicit instruction despite the spike's own recommendation.** The
  Phase 1 spike below found real accuracy/packaging concerns and its own writeup recommended NOT
  integrating; the ticket's reporter, after reviewing those findings, explicitly asked to proceed
  to Phase 2 anyway ("Let's do phase 2!!") — a legitimate call for the stakeholder to make once
  informed, not a reversal of the measurements themselves. **What Phase 2 actually shipped**:
  `DiarizationModelSpec` gained two additive fields, `engine: str = "pyannote"` (default preserves
  the one pre-existing entry unchanged, same trick ASR's `ModelSpec.engine` used for
  whisper/parakeet-tdt) and `max_speakers_supported: int | None = None`; a new registry entry,
  `"nvidia/diar_streaming_sortformer_4spk-v2.1"` (`engine="nemo_sortformer"`, `gated=False`,
  `supports_num_speakers_hint=False`, `measured_peak_vram_mb=1402`, `max_speakers_supported=4`) --
  opt-in via `model=`, the default stays pyannote. `live_stt/diarization.py`'s `load_pipeline`/
  `_diarize_file_direct` now dispatch on `spec.engine`: `_load_pyannote_pipeline`/`_run_pyannote`
  (the pre-existing logic, unchanged in behavior, just extracted) alongside new
  `_load_sortformer_model`/`_run_sortformer`, both normalizing into a new shared
  `_segments_to_house_json` helper (`annotation_to_house_json` now a thin adapter over it) so the
  `{task, model, num_speakers, segments, speakers}` wire contract
  `my-meeting-notes/app/services/diarize.py` depends on stays byte-identical regardless of engine.
  `_run_sortformer` parses Sortformer's confirmed `"start_sec end_sec speaker_label"` string output
  (`_parse_sortformer_segments`) and, per the spike's own recommendation, attaches an advisory
  `"warnings"` list entry to the house JSON when `num_speakers >= max_speakers_supported` --
  the closest thing to a typed signal achievable for the silent-cap failure mode found in Phase 1
  (a heuristic, not proof: a legitimate call with exactly 4 real speakers looks identical, but an
  honest "might be capped" beats the engine's own total silence). New
  `requirements-diarization-sortformer.txt` (`nemo_toolkit[asr]==3.0.0`, pinned to a real tagged
  release, not the HF README's floating `@main`), kept separate from
  `requirements-diarization.txt` one level further given nemo's heavier dependency tree. New
  Dockerfile stage `runtime-cuda-diarize-sortformer` (extends `runtime-cuda-diarize`), `build.sh
  --cuda --diarize --sortformer`. **A real, load-bearing correction found while implementing
  this**: the Phase 1 spike's "Python 3.14 packaging blocker" (`nv_one_logger_pytorch_lightning_
  integration`'s hard `Requires-Python <3.14` ceiling) turned out to be an artifact of the
  dev-host/GPU-box throwaway venvs used for the spike, which happen to run system Python 3.14 --
  it does NOT apply to `runtime-cuda`/`runtime-cuda-diarize`'s actual Python 3.12 base. Verified for
  real via a plain `docker run python:3.12-slim` install+import check (not assumed from the PyPI
  `Requires-Python: <3.14,>=3.9` classifier alone): `pip install nemo_toolkit[asr]==3.0.0` and
  `from nemo.collections.asr.models import SortformerEncLabelModel` both succeed cleanly under
  Python 3.12 with zero workarounds -- the packaging blocker was real for the spike's own venvs,
  but was never actually going to block a real container build. **What's proven**: 231 pre-existing
  unit tests unaffected, plus new tests (`tests/test_diarization_models.py`: the new fields'
  defaults preserve the pyannote entry, the new entry's real values, the default model is
  unaffected; `tests/test_diarization.py`'s new `TestParseSortformerSegments`/`TestSortformerEngine`
  classes: missing-dependency error, no-token-required, engine dispatch, the num_speakers-hint
  withholding, the cap-warning logic both firing and not firing, empty-result rejection, CUDA
  move+cleanup) against a fake `SortformerEncLabelModel` stand-in, same offline pattern the
  pyannote tests already use -- 245 total, 0 failed, via the canonical `./test.sh --docker` path.
  `docker build --check` confirms the new Dockerfile stage's syntax/ordering is clean. **What's NOT
  proven**: the new Dockerfile stage has NOT been built end-to-end for real (the full CUDA build
  chain underneath it is expensive and wasn't rebuilt from scratch for this change -- only the new
  pip-install layer was independently verified, in isolation, via the plain `python:3.12-slim`
  check above); no real GPU/production run of this integrated code path against a real model
  (the spike's own GPU numbers were gathered against a hand-rolled script, not this registry/
  dispatch code); the advisory `"warnings"` field has not been exercised against real >4-speaker
  audio through this actual code path (only via the fake-model unit tests); not deployed anywhere.
  The underlying accuracy gap and hard speaker cap found in Phase 1 are unchanged by this work --
  Phase 2 makes the engine selectable and gives callers an honest signal when the cap is likely
  hit, it does not fix either limitation.

- **NVIDIA Sortformer v2.1 diarization Phase 1 spike (Jira LS-4) — the investigation Phase 2 above
  was built on.** License terms and a reproducible install
  path were confirmed from primary sources, and a real install + real inference run was done in a
  throwaway venv on 10.100.0.50 (the RTX 3090 box), touching zero production code. **License is
  not a blocker** — `nvidia/diar_streaming_sortformer_4spk-v2.1`'s HF metadata and the actual NVIDIA
  Open Model License Agreement PDF (June 2024) confirm it's genuinely commercially usable (unlike
  the offline `diar_sortformer_4spk-v1`, which really is CC-BY-NC-4.0/non-commercial). **A
  reproducible pin exists** — `nemo.collections.asr.models.SortformerEncLabelModel` is present in
  tagged `nemo_toolkit` PyPI releases back through `2.2.0` (through `3.0.0`), so `pip install
  git+...@main` (the HF README's own instruction) is not actually necessary. Everything past that
  point is a mix of one real blocker and several real positives, and on balance does not clear this
  plan's own stated bar to proceed to a production integration phase:
  - **Real, non-trivial packaging blocker**: `nemo_toolkit[asr]` (both `3.0.0` and `2.7.3`) does
    NOT install cleanly on this repo's Python 3.14 baseline. `nv_one_logger_pytorch_lightning_
    integration>=2.3.1` (a hard transitive dependency) only ships wheels declaring `Requires-Python
    <3.14`, a genuine ceiling, not a resolver hiccup — worked around only by hand-building an empty
    stub wheel, then discovering `import nemo.collections.asr.models` unconditionally
    (non-lazily) instantiates a callback class that needs a *real* method from that same
    incompatible package, requiring a second hand-written no-op class dropped into `site-packages`
    before the import would even succeed. A separate, unrelated build failure
    (`kaldialign==0.8.0` vendoring pybind11 via a CMake too new for its own `CMakeLists.txt`) needed
    `cmake<4` pinned in the venv on top of that. None of this is something to ship in a Dockerfile
    as-is — a real fix would need either a dedicated older-Python venv/image just for this engine
    (not just a second `requirements-*.txt`, which was this plan's original assumption) or an
    upstream fix to `nv_one_logger_pytorch_lightning_integration` itself.
  - **Dependency coexistence with pyannote.audio: genuinely fine.** `pyannote.audio>=4.0.0` +
    `torch>=2.0.0` + `torchaudio>=2.0.0` installed into the *same* venv as nemo with zero resolver
    conflicts, and `import pyannote.audio` / `import nemo.collections.asr.models` both succeeded in
    one process. The risk flagged in the original plan did not materialize.
  - **CPU inference works, and is fast** — contrary to this spike's own prior assumption ("likely
    GPU-only in practice"): a 10s clip diarized in 0.41s, and full ~6-minute NOTSOFAR-1 meetings
    each took ~11s wall time on a 32-core CPU host (roughly RTF 32x), no errors.
  - **The 4-speaker cap fails silently, not loudly** — confirmed against the same `MTG_32089`
    fixture (5 real speakers: Sarah/Donald/Ron/Beth/Rachel) the pyannote baseline already used:
    `NUM_SPEAKERS=4` came back with `STATUS=OK`, no error, no warning. Donald's speech doesn't
    surface as a 5th cluster or an error — it's silently absorbed into another speaker's cluster,
    and Sarah's own cluster purity collapsed to 0.465 as a result. This is exactly the "silent wrong
    answer" failure shape this codebase's diarization/transcription error-handling has deliberately
    avoided everywhere else (see the `include_text`-without-`words` handling, or the "explicit
    correctly-typed failure" language elsewhere in this file).
  - **Accuracy, measured with the same rough 100ms-frame-purity approach `tools/diarize_call.py`
    uses (reimplemented inline for this spike, not byte-identical to that script — a caveat, not a
    guarantee of exact comparability): meaningfully below the existing pyannote baseline on both
    fixtures tried.** On `MTG_32089` itself (the exact file pyannote scored 0.813 on), Sortformer —
    degraded by the silent 4-speaker cap above — scored **0.748** overall frame agreement. On a
    second, in-spec ≤4-speaker meeting (`MTG_32000`, true count 4), Sortformer scored **0.674**
    (per-cluster purity 0.54–0.83) — still below pyannote's number, on a different file, so not a
    strictly apples-to-apples comparison, but the only in-spec data point gathered and not a
    favorable one.
  - **GPU-path performance/VRAM: since measured for real, once the shared RTX 3090 was freed up.**
    The first attempt found the card fully occupied by an unrelated tenant (~23.7GB used); once
    that tenant released it (confirmed via `nvidia-smi`: 24083 MiB free, zero compute-apps
    processes, both before and after this run — no contention this time), the same two fixtures
    were re-run on CUDA:

    | fixture | true spk | detected | segments | wall | peak VRAM (this PID) | frame agreement |
    |---|---|---|---|---|---|---|
    | `MTG_32089` (5-spk) | 5 | 4 (capped) | 163 | 1.44s | 1402 MiB | 0.7595 |
    | `MTG_32000` (4-spk, in-spec) | 4 | 4 | 210 | 1.06s | 1402 MiB | 0.6734 |

    Model load itself (`from_pretrained` + `.cuda()`) was ~1.23s — about the same as the CPU load
    time (~1.2s, mostly HF-cache I/O either way, not compute) — but **the actual `diarize()` call is
    where GPU wins**: ~8-10x faster than CPU's 10.7-11s wall time on the same two fixtures, not the
    ~19x seen for the existing pyannote engine on a longer file, but the same direction and a real,
    substantial speedup. The silent 4-speaker cap on `MTG_32089` reproduced identically on GPU (same
    failure shape: one real speaker's speech absorbed into another's cluster, weakest cluster
    purity 0.488). Accuracy came out marginally *higher* on GPU than CPU on both fixtures (0.7595 vs
    0.748; 0.6734 vs 0.674) — small, real differences, plausibly floating-point reduction-order
    differences between backends (the same class of effect this file's parakeet.cpp CPU/CUDA notes
    already document at length elsewhere) rather than "GPU is more accurate," and nowhere near
    enough to change the accuracy-regression conclusion below. **VRAM caveat**: both runs completed
    in ~1-1.4s, so a 0.5s-interval sampler only caught ~3 samples each — 1402 MiB is a real per-PID
    reading (isolated by PID via `nvidia-smi --query-compute-apps`, not just card-wide
    `memory.used`) but likely undersamples the true instantaneous peak during compute; treat it as
    a rough floor, not a calibrated peak the way the existing pyannote VRAM numbers elsewhere in
    this file are. One packaging improvement found on this second pass, worth keeping over the
    first pass's workaround: rather than hand-writing a no-op stub class for
    `nv_one_logger_pytorch_lightning_integration`'s unconditional-instantiation problem, repackaging
    the real PyPI wheel with just its `Requires-Python: <3.14` constraint stripped from `METADATA`
    (RECORD hashes regenerated to match) let the real package install and import cleanly with no
    crash and no second workaround needed — a cleaner fix than the original stub-class approach,
    though still not something to ship as-is (patching a third-party wheel's metadata by hand in a
    Dockerfile is exactly the kind of fragile step this file's own conventions warn against
    elsewhere).

  **Net effect of this spike**: the plan's own exit criteria for proceeding to a Phase 2 production
  integration ("accuracy on a ≤4-speaker fixture at or above pyannote's baseline," "no unresolved
  dependency conflict") are not met — the accuracy bar was missed on the one in-spec data point
  gathered, and a new, unanticipated Python-3.14 packaging blocker was found that the original plan
  did not account for. **GPU access being freed up and re-tested did not change this**: GPU gives a
  real ~8-10x wall-time speedup over CPU, same direction as pyannote's own CPU/CUDA numbers
  elsewhere in this file, but accuracy on GPU is statistically indistinguishable from CPU (both
  still below the pyannote baseline) and the silent 4-speaker cap and the Python-3.14 packaging
  blocker are both backend-independent. Recommendation on LS-4: do not proceed to integration at
  this time. The genuinely good news found along the way (license, pyannote coexistence, CPU AND
  now GPU speed) would still
  apply to a future revisit if a later Sortformer release lifts the 4-speaker cap or the
  `nv_one_logger` Python-version ceiling is fixed upstream — this is a "not now," not a "never."

- **One image tag, full stop (LS-5, post-7d) — extends the "no more GPU/CPU tags" goal past ASR
  to diarization engines too, verified for real end-to-end.** Before this, getting diarization at
  all meant choosing a separately-BUILT image (`runtime-cuda-diarize` for pyannote,
  `runtime-cuda-diarize-sortformer` for +nemo) at deploy time — exactly the per-capability
  image-tag proliferation the rest of LS-5 already eliminated for ASR's cpu/cuda split, just not
  yet applied to this corner. Closed the same way: a new `live_stt/diarization_installer.py`
  (the diarization-engine analogue of `live_stt/backends/installer.py`) that `pip install --target
  <persistent dir> -r <requirements file>`s an engine's dependency tree on demand, via
  `POST /api/diarization-engines/install {"engine": "pyannote" | "nemo_sortformer"}` — the
  requirements files themselves (`requirements-diarization.txt`, `requirements-diarization-
  sortformer.txt`) are still shipped as plain files in the image (so exact, repo-pinned versions
  install regardless of what the repo's default branch has since changed), just no longer
  `RUN pip install`ed at build time. `live_stt/diarization.py`'s `_ensure_deps_on_path()` prepends
  the installed directory to `sys.path` immediately before each engine's lazy import, in EVERY
  process that might load one — the main server process AND, critically, the
  `live_stt.diarize_worker` subprocess `diarize_file()` spawns by default — so an engine installed
  once persists across `docker recreate` (same already-mounted `/app/data` volume as
  `backends_dir`/`db_path`) with no re-run-pip-on-every-restart step needed. The Dockerfile's
  `runtime-cuda`, `runtime-cuda-diarize`, and `runtime-cuda-diarize-sortformer` stages are DELETED
  (not kept as empty aliases the way `runtime-cuda` briefly was in 7d) — there is exactly one
  `runtime` stage/tag now, with `ffmpeg` baked in unconditionally (small system package pyannote's
  torchcodec needs at import time once installed; the actual heavy ML dependency trees stay
  runtime-installable, ffmpeg does not need to be) and `HF_HOME` pointed at the mounted volume
  unconditionally too (harmless before any diarization engine is installed). `build.sh` lost its
  `--cuda`/`--diarize`/`--sortformer` flags entirely — one target, one tag family, always.
  `bamboo-specs.yaml` collapsed from three parallel jobs (plain/CUDA/CUDA+diarize) to one, which
  also incidentally closes the real disk-exhaustion failure a 3-variant-every-push shape caused
  (see the LIV-LIV-35 Bamboo entry elsewhere in this project's history) — not by tuning agent disk
  quotas, but by there no longer being three multi-GB variants to build on every push at all.
  **Verified for real, not just unit-tested**: built the new single `runtime` image fresh, ran it
  with NO diarization dependency baked in (confirmed `ModuleNotFoundError: No module named
  'pyannote'` before install), called `POST /api/diarization-engines/install {"engine":
  "pyannote"}` against the running container (a real `pip install`, several minutes, real
  torch/pyannote.audio download), and then — in the SAME already-running container, no restart —
  confirmed three separate ways that it became usable: (1) `live_stt.diarization.load_pipeline()`
  called directly got past the import entirely and reached the (expected, token-related)
  `DiarizationError`, not `ModuleNotFoundError`; (2) the real `live_stt.diarize_worker` subprocess
  — the actual code path `diarize_file()` uses by default in production — invoked standalone
  against a synthetic silent WAV showed the identical result, proving the sys.path bootstrap works
  in the subprocess that matters, not just the parent process; (3) `GET /api/diarization-engines`
  correctly flipped `pyannote.installed` from `false` to `true`. Also redeployed for real to the
  actual 10.100.0.50 production container (`ai.yml`, home-docker-script repo, switched from
  `:latest-cuda-diarize` to the single `:latest` tag) and re-verified `POST /v1/audio/diarization`
  went from a real `503` (module missing on the plain pre-collapse image) back to functioning after
  the redeploy. **What's not yet done**: the admin dashboard has no UI for the new
  `/api/diarization-engines` endpoints (JSON API only, mirroring how `/api/backends` started);
  `nemo_sortformer`'s runtime-install path is covered by the same code and by unit tests but was
  NOT independently re-verified against a real `pip install` the way pyannote's was in this pass
  (same code path, not itself proof); and `ai.env`/`ai.yml`'s GPU sizing comments still describe
  the old baked-image assumptions in a couple of places not touched by this specific change.

- **Both GPUs (Quadro P1000, sm_61, 4GB + RTX 3090, sm_86) -- every GPU path verified on the P1000;
  the 3090 was swapped out of 10.100.0.50 and could NOT be re-run.** The box's card changed from the
  3090 to a P1000 and every CUDA path failed: `no kernel image is available` (ggml/torch) and
  `cuDNN ... not compatible with devices with SM < 7.5`. Root cause: **CUDA 13 dropped Pascal
  (sm_6x)** and every CUDA artifact we consumed was CUDA 13 (the parakeet release asset, the
  `ghcr.io/ggml-org/whisper.cpp:main-cuda` image, and PyPI's default torch wheel). Fixes, all
  CUDA 12: (1) `parakeet:cuda` now uses upstream's `parakeet-v0.5.0-lib-linux-cuda12-x64.tar.gz`
  (SASS sm_86/89/120/121 + PTX 50..90 -- on the P1000 it JIT-compiles the PTX, ~15s on the first
  request). (2) `whisper:cuda` is now our OWN build -- upstream publishes no CUDA 12 whisper
  artifact -- `scripts/build_whisper_cuda12.sh` / `scripts/whisper-cuda12.Dockerfile` (whisper.cpp
  v1.9.4, CUDA 12.8.1, SASS+PTX for sm_61/75/80/86, `GGML_NATIVE=OFF`, `GGML_CUDA_NCCL=OFF` --
  leaving NCCL on made libggml-cuda need libnccl.so.2 and the worker died at startup; the build now
  fails if the bundle has an unresolved lib). It is a `github_release` entry pointing at
  `stone-shi-org/live-stt` tag `backend-whisper-v1.9.4-cuda12` -- **that release asset must be
  uploaded by hand before runtime install works** (tarball sha256 `a02eef7d...`, in the registry).
  (3) `live_stt/torch_index.py`: the diarization/TTS installers add
  `--extra-index-url https://download.pytorch.org/whl/cu126` so pip picks `torch 2.14.1+cu126`
  (sm_60 SASS, cuDNN 9.10; override with `LSTT_TORCH_INDEX_URL`, empty = PyPI only). (4) Dockerfile
  sets `CUDA_CACHE_PATH`/`CUDA_CACHE_MAXSIZE` onto the persistent volume so the PTX JIT cost is paid
  once, not every restart. **Verified on the real P1000** (throwaway containers, production
  untouched): streaming gRPC (parakeet EOU), batch HTTP for nemotron/parakeet-tdt and all 5 whisper
  models, pyannote (full 358s meeting: 5/5 speakers, 130 segments = same as the 3090, 48s, peak VRAM
  3073 MiB), Sortformer (15s, 2015 MiB), Kokoro. **Not verified:** nothing ran on the 3090 after the
  change -- `cuobjdump` shows native sm_86 SASS in both CUDA libs and cu126 torch covers sm_86, so it
  should work, but that is inference, not a run. The VRAM admission defaults (`vram_per_worker_mb`
  3000, `vram_reserve_mb` 2000, `diarization_vram_mb` 13000) are sized for 24GB and reject EVERYTHING
  on a 4GB card -- they need per-card values (measured on the P1000: whisper-large-v3-turbo ~2.0GB,
  parakeet-tdt ~1.9GB, pyannote ~3.1GB, Kokoro idle ~1GB held warm), and the pyannote+Kokoro+ASR
  combination does not fit 4GB at once. **Also found:** when a worker crashes at startup,
  `CallSession`'s cold-recovery loop respawns it until it gives up and the batch endpoint returned
  HTTP 200 with `{"text": ""}` instead of an error -- a silent failure, not fixed here.

- **Upgrading an existing deployment to the CUDA 12 artifacts (found by testing the real redeployed
  P1000 box over its API -- the first version of the change above could not upgrade in place).**
  `installer.install()`/the deps installers treat "already installed" as a no-op, and (1)
  `parakeet:cuda`'s new asset kept the OLD asset's tag (`v0.5.0`) so it looked installed, (2) the
  diarization/TTS `.installed` markers carried no record of which torch they were built from. Fixes:
  `BackendSpec.version` overrides the install label without changing the download tag
  (`parakeet:cuda` is now `v0.5.0-cuda12`; install it, then `POST /api/backends/activate` -- install
  never activates); torch-based engines (pyannote/nemo_sortformer/kokoro, not piper) write
  `torch-index=<url>` into their marker, a legacy `1` marker is "stale", and
  `POST .../install` on a stale engine builds a replacement in `<engine>.new` and swaps it in only on
  success (old tree keeps serving, a failed rebuild leaves it untouched); `GET` engine status gains
  `"stale"`; unknown engine names are now HTTP 400 not 502. Unit-tested (`tests/test_stale_deps_reinstall.py`);
  the real-pip swap is first exercised by the redeploy, not by a container test.

- **VRAM admission is per model, card-relative, reclaiming, and hot-reloadable (`live_stt/vram.py`)
  -- replaces the flat per-path constants that blocked every GPU request on the 4GB P1000.** The
  old gates compared raw free VRAM with `vram_per_worker_mb + vram_reserve_mb` (3000+2000 for ANY
  ASR model, even one needing ~0.3 GB), `diarization_vram_mb` (13000) and `tts_vram_mb`, and
  retuning needed a restart. Now: (1) each model's own figure is required -- `ModelSpec.vram_mb`,
  `DiarizationModelSpec.vram_mb` (deliberately NOT `measured_peak_vram_mb`: PyTorch's caching
  allocator grew pyannote to ~11.4 GB on the 3090 but the same job ran in ~3.1 GB on the P1000),
  TTS `measured_peak_vram_mb`; the flat settings are only the fallback for an unmeasured model, and
  `vram_overrides` ({model_key: MB}) is the explicit override. Not "unset means auto": the settings
  DB is seeded with every field on first boot, so existing deployments already store the old flat
  values and an auto sentinel would never apply to them. (2) reserve = max(`vram_reserve_mb`,
  `vram_reserve_pct`% of total), ~0.4 GB on 4 GB and ~2.4 GB on 24 GB. (3) When short, idle warm
  workers (STT standby pool, the warm TTS worker via non-blocking `TTSWorkerManager.stop_if_idle()`)
  are evicted and free VRAM re-read for up to 3s before rejecting; busy workers and calls are never
  touched, and a TTS request skips the gate if the warm worker already holds that model. (4) All
  VRAM fields are in `HOT_RELOAD_FIELDS` (they were only ever read per request). The gRPC gate moved
  from before the first message to after model resolution (it needs the model) and runs in a thread.
  `/v1/models` shows each model's `vram_mb`, `/api/stats.gpu.reserve_mb` the reserve. The ASR
  figures are 20s-clip per-process peaks (larger of P1000/3090, +~15%), except realtime_eou, sized
  from the 300s CUDA Gate A plateau (1828 MB); long streaming calls on the other parakeet models
  are not measured. Not handled, as before: two requests checked at the same instant can both pass.

- **parakeet-tdt batch OOM on long uploads -- full O(T^2) attention below ~11 min (fixed by forcing
  local attention, not yet re-measured after the fix).** A real user upload to the deployed P1000
  died with `cudaMalloc failed: out of memory` (a 5.2 GB compute buffer) and HTTP 500 "worker
  connection lost". Reproduced through the API with real meeting audio: **358s needed a 5,051 MiB
  buffer, 600s needed 14,004 MiB** -- 2.77x for 1.68x the length, i.e. quadratic. Cause, read in the
  v0.5.0 source (`src/encoder.cpp::local_attn_window`): parakeet.cpp uses FULL relative-position
  attention for any clip up to 8192 encoder frames (~11 min at 80ms/frame) and only switches to
  NeMo's banded `rel_pos_local_attn [128,128]` (linear memory) above that -- a threshold sized for big
  GPUs. On 4 GB, full attention tops out around ~3 min of audio. Its `PARAKEET_ATT_CONTEXT` env
  override was never set by this service. Fix: `Settings.parakeet_tdt_att_context` (default 128,
  hot-reloadable, 0 = upstream auto) is passed as `PARAKEET_ATT_CONTEXT` to TDT workers only
  (`CallSession._extra_env`), through BOTH spawn paths, and is part of `StandbyKey` so a standby
  spawned under another value is never reused. Clips under ~20s fit inside the window, so their
  output is unchanged. Tested against real fake-worker subprocesses (`att_context_received` echo).
  **Still open:** the post-fix VRAM-vs-duration curve and the accuracy cost of local attention on
  mid-length audio are unmeasured; `ModelSpec.vram_mb` for TDT (2300) is a fixed figure while its
  real need grows with upload length, so a long enough upload can still OOM past admission.

- **Nemotron-3.5-Transcribe-30B-A4B speaker-attributed post-call transcripts (LS-19) -- built,
  verified for real on homesrv3's RTX 3090 (benchmark gate met: cpWER 0.295, DER 0.054), not yet
  deployed to live-stt-2.** See "Fourth engine: Nemotron-3.5-Transcribe" below.
- **Not yet built:** the AudioRing/backpressure design and its drift watchdog (`queue_max_sec`,
  `ring_history_sec`, `warn_behind_sec`, `abort_behind_sec` exist as `Settings` fields, referenced
  in a docstring, but nothing reads them yet — `feed_audio()` just buffers to one model chunk and
  calls the worker; there is no bounded ring, no drop-oldest policy, and no `behind_sec`
  computation). `LSTT_AUDIO_DUMP` is validated at startup but has nothing to act on (no ring buffer
  to dump from). Sending a live `Warning{SERVER_DRAINING}` event into an *already-open* stream when
  a drain starts is also not implemented — draining currently only blocks *new* admission; an
  active call gets no in-band notice that a deadline is coming, it just has up to
  `drain_timeout_sec` to finish naturally before `grpc.aio`'s own stop-grace forcibly ends it.
  Prometheus scrape-job/Grafana dashboard JSON, long-call and concurrency tests: not written yet
  either. (The CUDA build is no longer on this list — see the Phase 5 entry above.)

## Phase 1 measurements (all three gates, run for real on this repo's CPU build)

**Gate A — leak curve.** See the top of this file. `tools/leak_curve.py --condition silence
--audio-sec 600` and `--condition speech --audio-fixture ~/src/transcript/output.wav --audio-sec
600`, both at `n_threads=4`: **0.076 MB/s (silence, R²=0.69) and 0.085 MB/s (speech, R²=0.87)** —
same order of magnitude between conditions, so the leak (what little there is) tracks fed audio
roughly evenly, not emitted tokens specifically. `tests/test_leak_curve.py` pins a wide tripwire
band around this (0.02–0.6 MB/s) as a 90s-run regression check.

**Gate B — thread sweep.** `tools/thread_sweep.py`, 60s of real speech per `n_threads` value, on
this 6-core host:

| n_threads | rtfx | aggregate throughput at W = floor(6×0.8/n_threads) |
|---|---|---|
| 1 | 2.48 | W=4 → **9.92** |
| 2 | 3.87 | W=2 → 7.74 |
| 3 | 4.85 | W=1 → 4.85 |
| 4 | 5.54 | W=1 → 5.54 |
| 6 | 4.75 | W=1 → 4.75 (more threads than cores available for anything else — worse than 4) |

Non-obvious finding: per-thread returns are sharply sub-linear for this model (4x the threads
only bought 2.2x the speed), so **more single-threaded workers beat fewer multi-threaded ones** on
aggregate throughput here — `n_threads_per_worker=1` is the config default. Caveat: this measures
one stream at a time, not real concurrent contention (shared L3/memory bandwidth across
simultaneously-running workers is untested) — a Phase 4 concurrency test on a real multi-core box
is still needed before trusting the W=4 number as a production capacity figure, and this sweep is
dev-host-specific (6 cores) regardless.

**Gate C — telephony band penalty.** `tools/telephony_band_wer.py` against NOTSOFAR-1 meeting
`MTG_32089` (far-field single-channel audio, ~6 min, 1130 reference words):

| arm | WER |
|---|---|
| native (16kHz) | 51.8% |
| linear 8kHz roundtrip (no mu-law) | 67.7% (+15.9 points vs native) |
| mu-law 8kHz roundtrip (full telephony leg) | 70.4% (+18.7 points vs native) |

Narrowbanding costs a real, substantial WER penalty (~30-35% relative), and **most of it is
bandwidth loss, not mu-law's quantization** (mu-law-only cost beyond linear-8kHz: +2.7 points).
Caveat: this is one hard far-field, multi-speaker, single-channel meeting condition — harder than
a real two-party phone call is likely to be, so the *absolute* WER here (51.8% even at native
16kHz) should not be read as "what a phone call will score." The point is the *shape* of the
penalty, not the absolute number, and `tests/test_telephony_band.py` pins the recorded deltas
(with ±0.15 slack) plus the structural claim (`bandwidth_only > codec_only`) as a regression check.

Reproducing Gate C needs `pip install audioop-lts` in the venv (not in `requirements.txt` — it's
only used by `tools/telephony_band_wer.py`'s mu-law *encode* step, which exists purely to simulate
the encode side of a telephony leg for this diagnostic; the service itself never encodes G.711,
only decodes it, so this is deliberately not a runtime dependency of anything under `live_stt/`).

## Model choice

Ships both, default `realtime_eou_120m-v1`:

| | `realtime_eou_120m-v1` (default) | `nemotron-3.5-asr-streaming-0.6b` |
|---|---|---|
| Languages | English only | 40 locales (19 production-ready) |
| `<EOU>`/`<EOB>` | **Yes** — real vocab entries, p50 ~160ms | **No** — its special tokens are language tags (`<en-US>`, ...); parakeet.cpp resolves EOU by vocab lookup so `eou_id_` stays -1 and `*eou_out`/`"eou"` is always 0. **Do not build turn detection on it.** |
| Punctuation/caps | No | Yes |
| Chunk size | 160ms (baked into the GGUF) | 320ms (baked into the GGUF) |
| Quirk | — | Leaks a language tag into `text`, e.g. `"...eyes. <en-US> It is..."` — stripped by `live_stt/models.py::strip_language_tag` when `strip_language_tag=True` |

The EOU model is the default because its real `<EOU>` makes the worker-rotation cut point exact
(cut at the boundary, no fuzzy text alignment) and it's ~5x cheaper per stream. `StreamConfig.model`
/ `.language` select nemotron for multilingual calls.

## Second engine: whisper.cpp (batch-only, `POST /v1/audio/transcriptions` only)

Added to support `whisper-large-v3-turbo-q8_0` and the wider whisper family. **Not a
model-registry addition** — whisper.cpp (`worker/third_party/whisper.cpp`, a real git submodule,
pinned SHA `c4ac0012`) is architecturally incompatible with parakeet.cpp's streaming C API: a
different, legacy model file format (its own `ggml-*.bin`, confirmed live against the real
`ggerganov/whisper.cpp` HF repo listing — **not GGUF**, despite `ModelSpec.gguf_filename`'s name;
that field is kept as one string for both engines since it's only ever used as "the model
filename to join onto `models_dir`", which doesn't care about the actual format) and no genuine
incremental encoder/decoder state (`examples/stream/stream.cpp` in the real upstream source just
re-runs `whisper_full()` over a manually reconstructed sliding window every iteration, not a real
carried state — confirmed by reading it, not assumed).

Given that, whisper is exposed as **batch-only**, via a **second, statically-linked worker
binary** (`live_stt_worker_whisper`, built from `worker/main_whisper.cpp` +
`worker/session_whisper.{hpp,cpp}`, a new target in the same `worker/CMakeLists.txt` project) —
never through the streaming gRPC `Transcribe` RPC. `live_stt/servicer.py` aborts any whisper-family
model with `INVALID_ARGUMENT` immediately after `models.resolve()`, before a worker is ever
spawned; `live_stt/transcribe_http.py` needed **zero changes** since it was already engine-agnostic.
`ModelSpec` gained two additive fields (`engine: str = "parakeet"`, `streaming_capable: bool =
True` — both defaults preserve the two pre-existing entries unchanged): `engine` picks which
`WorkerHandle.spawn()` binary/lib-dir/thread-count triple `live_stt/session.py::_spawn_worker`
uses (`Settings.worker_bin_whisper`/`worker_ggml_lib_dir_whisper`/`n_threads_whisper`, parallel to
the existing parakeet fields), and `streaming_capable=False` is checked in two places: the gRPC
gate above, and `CallSession._should_start_rotation`, which now short-circuits to "never rotate"
for these models — **a real correctness hazard this addition surfaced**: whisper's worker only
emits a transcript at `finalize()` (its `Session::feed()` just buffers PCM, no inference — see
`worker/session_whisper.hpp`'s header comment), so a rotation SIGKILLing the active worker
mid-buffer would silently drop everything fed so far, unlike parakeet's streaming engine where
every word up to that point was already captured progressively. Long HTTP uploads for whisper
rely on `max_call_sec`/`finalize_timeout_sec` as the outer bound instead.

Model registry (`live_stt/models.py`), files verified live against the real HF repo (sha256 from
`x-linked-etag`, same methodology `scripts/fetch_model.sh` already used for parakeet's entries;
`q8_0` does not exist for every size upstream — confirmed `ggml-large-v3-q8_0.bin` 404s there, so
that entry uses `q5_0` instead of the ~3GB unquantized file):

| key | file | quant | multilingual |
|---|---|---|---|
| `whisper-base.en-q8_0` | `ggml-base.en-q8_0.bin` (82MB) | q8_0 | no |
| `whisper-small-q8_0` | `ggml-small-q8_0.bin` | q8_0 | yes |
| `whisper-medium-q8_0` | `ggml-medium-q8_0.bin` | q8_0 | yes |
| `whisper-large-v3-q5_0` | `ggml-large-v3-q5_0.bin` | q5_0 | yes |
| `whisper-large-v3-turbo-q8_0` (`DEFAULT_WHISPER_MODEL_KEY`) | `ggml-large-v3-turbo-q8_0.bin` | q8_0 | yes |

**Real build/link gotchas found while vendoring this (three, none would have been caught by
reading either project's docs):**
- **`whisper.h` itself `#include`s `ggml.h`** — its public struct fields (`whisper_context_params`
  etc) reference ggml types directly, so `whisper_lib`'s `INTERFACE_INCLUDE_DIRECTORIES` in
  `worker/CMakeLists.txt` needs whisper.cpp's vendored `ggml/include` on the path too, not just
  whisper's own `include/`. Found by actually compiling `session_whisper.cpp` — the header alone
  didn't make this obvious.
- **whisper.cpp's vendored ggml links fully STATIC (`.a`, no `.so` at all) given
  `-DBUILD_SHARED_LIBS=OFF`, unlike parakeet.cpp's own vendored ggml copy**, which (per this file's
  parakeet build notes) builds shared `.so`s "regardless" of `PARAKEET_SHARED`. Verified by
  actually building both side by side, same host, same day — a genuine difference between the two
  projects' ggml pins/CMake wiring, not a parameter this repo forgot to pass. Consequence:
  `live_stt_worker_whisper` is a single self-contained static executable with no `$ORIGIN`-resolved
  `.so`s to co-locate at all — the "two identically-named `.so`s from different builds silently
  clobbering each other if copied into the same runtime directory" landmine this two-engine design
  originally guarded against (separate `/app/worker/whisper/` subdirectory in the Dockerfile) does
  not actually apply to whisper's artifacts; the subdirectory is kept for clarity, not because it's
  load-bearing.
- **Static-linking surfaces OpenMP as the final executable's own link problem.** whisper's vendored
  ggml-cpu is compiled with `-fopenmp` (its CMake found and enabled OpenMP; parakeet's ggml-cpu
  build here does not need this) — `GOMP_barrier`/`GOMP_parallel`/`omp_get_thread_num` etc only
  resolve at link time via the OpenMP runtime, invisible when ggml is a `.so` (resolved at `dlopen`
  time instead) but a hard `undefined reference` when everything is static, as here. Fixed with
  `find_package(OpenMP REQUIRED)` + linking `OpenMP::OpenMP_CXX` into `live_stt_worker_whisper`.
  `libgomp.so.1` (the one real shared runtime dependency this leaves) is already installed in the
  Dockerfile's `runtime` stage for the parakeet worker's benefit, so no new apt package was needed.

Word-level timestamps: whisper.cpp's public API exposes per-token data
(`whisper_full_get_token_data`, `t0`/`t1` in centiseconds, `p` = probability) but not per-word —
`worker/session_whisper.cpp` groups BPE token pieces into words on the upstream convention (a piece
starting with a leading space begins a new word), skipping tokens with `id >=
whisper_token_eot(ctx)` (special/timestamp control tokens). Confidence is the mean token
probability within each word. This is the same grouping heuristic whisper.cpp's own
`examples/main.cpp` uses for word-level output, not an invented one.

**What's proven, for real, not simulated:** the whole build chain — submodule vendored, standalone
CMake build (`scripts/build_worker.sh`, extended for this), the new `live_stt_worker_whisper`
target, and a full `docker build --target runtime` — all actually run, not just written; the
resulting container's `ldd` on both worker binaries shows every dependency resolving with no
collision between the two engines' libraries. **Two real models**, both fetched and
sha256-verified for real against the live HF repo — `whisper-base.en-q8_0` (82MB) and
`whisper-large-v3-turbo-q8_0` (874MB, the exact model originally requested) — were each fed the
same real 20s speech window (`~/src/transcript/output.wav` @ 18.0s) this file's own "Serious open
risk" entry already uses as its reference fixture, through the real compiled binary, via
`tests/test_capi_smoke_whisper.py` (the whisper analogue of `test_capi_smoke.py`, same
real-subprocess-over-real-IPC pattern, `worker_harness.py` now parameterized to drive either
binary, both runs 6/6 green). `base.en` produced a correct, properly punctuated transcript ("Yes,
absolutely. Okay, perfect. Well, yeah, I'm happy to kind of dive straight in then...") with sane,
monotonic per-word timestamps; `large-v3-turbo` was verified the same way (word-count/monotonicity/
expected-substring assertions all passed) but its exact transcript text wasn't separately
eyeballed the way base.en's was. The `streaming_capable` gate (gRPC rejects, HTTP accepts) and the
rotation-disable fix are both covered by real tests (`tests/test_servicer.py`,
`tests/test_session.py`, `tests/test_transcribe_http.py`), and the full existing unit suite passes
unmodified inside the real `test-unit` Docker image, confirming nothing about the parakeet path
regressed.

### GPU (CUDA) follow-up, done for real on the actual RTX 3090

Whisper's CPU-only scope above was a deliberate first cut, not a limitation of the engine — CUDA
support was added right after as a real follow-up, mirroring parakeet's own CPU-first-then-GPU
phase split. `worker/session_whisper.cpp` now threads a real `use_gpu` flag into
`whisper_context_params` (`cparams.use_gpu`, `cparams.gpu_device = 0`), sent through the CONFIG
frame's `"use_gpu"` field (harmless no-op for the parakeet engine's `main.cpp`, which never reads
it) and derived in `live_stt/session.py::_spawn_worker` from `Settings.backend == "cuda"` — the
same one image-wide CPU/CUDA choice already used for parakeet's metrics label, not a second knob.

**Three real, sequential link errors found building `worker/CMakeLists.txt`'s whisper-CUDA block
(each one hid behind the last, the same pattern this file's parakeet CUDA notes already
describe)** — all root-caused by the SAME underlying gap: whisper's `libggml-cuda.a` is imported
via a plain `find_library()` + `target_link_libraries()`, which (unlike a real CMake package
config) carries none of ggml's OWN internal link relationships forward, so every library ggml-cuda
itself needed becomes this executable's own unresolved-symbol problem the moment it's linked
statically instead of as a `.so` (a `.so`'s own transitive needs are resolved by the dynamic loader
at load time instead — this is also *why* parakeet's own CUDA worker never needed any of the three
fixes below: its ggml-cuda is shared, not static):
1. **`cudaLaunchKernel`/`__cudaPushCallConfiguration`/`cudaStreamCreateWithFlags` undefined** — the
   CUDA Runtime API's triple-chevron kernel-launch ABI, a different API surface than the Driver API
   (`CUDA::cuda_driver`) parakeet's block already links. Fixed with `CUDA::cudart_static`.
2. **`cublasCreate_v2`/`cublasSgemm_v2`/`cublasGemmStridedBatchedEx` undefined** — ggml's matmul
   kernels dispatch to cuBLAS for GEMM rather than reimplementing it, a wholly separate CUDA-toolkit
   library. Fixed with `CUDA::cublas_static` + `CUDA::cublasLt_static` (cuBLAS's static build splits
   its lightweight-template-GEMM backend out separately) + `CUDA::culibos` (a small helper static lib
   `cublas_static` itself needs).
3. **`ncclCommInitAll`/`ncclAllReduce`/`ncclGetErrorString` undefined** — ggml's CMake defaults
   `GGML_CUDA_NCCL=ON` whenever it finds NCCL (multi-GPU tensor-parallel collective comms), which the
   CUDA devel image does. 10.100.0.50 is a single-GPU box (one RTX 3090, see "Ops notes"), so this is
   dead weight, not a missing link target — fixed by disabling it at configure time
   (`-DGGML_CUDA_NCCL=OFF`, both in `scripts/build_worker.sh` and the Dockerfile) rather than also
   linking NCCL for a feature nothing here will ever use.

**A real, caught-before-shipping image-bloat mistake**: an earlier version of the `runtime-cuda`
stage defensively copied whisper's *whole* `build-whisper/ggml/src/` directory alongside the binary
"in case" it needed co-located `.so`s (mirroring parakeet's own CUDA `.so`-copying necessity) — but
once actually built and `ldd`-inspected, `live_stt_worker_whisper` turned out to need **none** of
it: with `_static` linked throughout, its only real runtime dependencies are `libgomp.so.1` and the
driver's `libcuda.so.1`, both resolved via the ordinary system path. That "just in case" copy was
adding ~72MB of dead static archives (`libggml-cuda.a` alone is ~70MB) to the image for nothing —
removed once the real `ldd` output made the mistake visible, not left in as defensive padding.

**One real, unavoidable cost of the static-linking choice, worth knowing before deploying this**:
`live_stt_worker_whisper`'s CUDA build is **~812MB**, roughly 350x its CPU-only sibling (~2.3MB) —
`cudart_static`/`cublas_static`/`cublasLt_static` bundle a large number of precompiled GEMM kernel
variants directly into the executable. Not a bug, but a real image-size tradeoff of "static
everything" that a `.so`-based approach (like parakeet's own CUDA path) would not pay; not revisited
in this pass since the resulting image still built and ran correctly, but worth remembering if image
pull time/registry storage on a repeatedly-redeployed host ever becomes a concern.

**Verified for real on the actual RTX 3090 (10.100.0.50), not assumed from a clean compile**: the
compiled CUDA binary was extracted from the built image (`docker cp`), copied to 10.100.0.50 via
`scp` along with the `base.en-q8_0` model and a short real-speech clip, and run inside a real
`--gpus all` container there (reusing the already-resident, already-vetted production
`live-stt:latest-cuda-diarize` image as the execution environment — no new base image pull needed,
and the live compose stack/deployed container was never touched). Real log lines confirm actual GPU
execution, not a silent CPU fallback: `ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24123
MiB): Device 0: NVIDIA GeForce RTX 3090, compute capability 8.6` and `whisper_backend_init_gpu:
using CUDA0 backend`; the READY frame's `gpu_requested: true` confirms the Python-to-C++ wiring
carried the flag through correctly; and the resulting transcript was byte-for-byte the same correct
text the CPU path already produced for the same clip. Test artifacts were cleaned up from
10.100.0.50 afterward (`rm -rf` the scratch dir) rather than left on a disk-constrained shared box.

**What's NOT proven / explicitly out of scope even after this follow-up:** `n_threads_whisper=4` is
still an unmeasured default (unrelated to CPU vs GPU). `whisper-small-q8_0`, `whisper-medium-q8_0`,
and `whisper-large-v3-q5_0` still weren't independently fetched/smoke-tested on either backend — same
code path as the two models that were, not itself proof. **The CUDA verification above used only
`base.en` (82MB) for practicality (scp/bandwidth), not `large-v3-turbo` — same code path, same
`use_gpu` wiring, not independently re-run on GPU.** VRAM behavior for the whisper engine
specifically (peak usage, whether it fits alongside a concurrent parakeet worker and LocalAI on the
same shared card) was not measured — the pre-existing `vram_per_worker_mb=3000`/`vram_reserve_mb=2000`
budget (already flagged elsewhere in this file as uncalibrated guesses for parakeet) is reused
as-is via the VRAM-admission-gap fix below, not re-tuned for whisper's actual footprint. A real
`docker compose up`/redeploy of either the CPU or GPU whisper path to any actual host has still not
been done — only local `docker build`/`docker run`/`ldd` checks plus the one-off manual GPU
verification described above.

### A pre-existing admission gap, closed as part of this GPU work

While wiring `use_gpu` through, found that `live_stt/transcribe_http.py` — the batch HTTP endpoint,
and (per the "batch-only" design above) whisper's **only** entry point — never checked free VRAM
before admitting a call on a `cuda` backend, unlike `live_stt/servicer.py`'s gRPC `Transcribe`,
which has always gated on `gpu.free_vram_mb()` before admission (a CUDA allocation failure is an
`abort()`, not a catchable exception). This gap pre-dates whisper entirely — any HTTP-uploaded
parakeet transcription on a CUDA backend could already bypass it — but was low-consequence while
every registered model was parakeet-family (gRPC being the primary path). Now that whisper is
reachable *exclusively* through this endpoint, 100% of a whisper-on-GPU deployment's traffic would
otherwise skip the gate entirely. Fixed by adding the identical check (same `gpu.free_vram_mb()`
call, same `vram_per_worker_mb + vram_reserve_mb` threshold, same ordering before the cheaper
call-slot check) to `handle_transcribe_request`, covered by two new real tests
(`tests/test_transcribe_http.py`: the reject path with VRAM patched low, and a `cpu`-backend test
pinning that the check is skipped entirely, not merely tolerant of a `None` reading). The gRPC
side's own reject branch remains unexercised under real contention, same documented caveat as
before — this fix makes the two paths consistent, not the untested branch itself newly verified.

## Third engine: Parakeet TDT (batch-only, `POST /v1/audio/transcriptions` only)

Added to support `parakeet-tdt-0.6b-v3` (`DEFAULT_PARAKEET_TDT_MODEL_KEY`).

NVIDIA's Parakeet TDT models (FastConformer with Token-and-Duration Transducer architecture)
are supported offline in the vendored `parakeet.cpp` submodule at tag `v0.5.0-1-ge75de9b`, but
its streaming session (`src/streaming.cpp`) asserts `joint_.num_durations() == 0` (RNN-T only).

Following the precedent established by whisper.cpp, Parakeet TDT is exposed as a **batch-only
worker binary** (`live_stt_worker_parakeet_tdt`, built from `worker/main_parakeet_tdt.cpp` +
`worker/session_parakeet_tdt.{hpp,cpp}`) linking against `libparakeet.a` and ggml libraries.
Audio is buffered during `feed()` without per-chunk inference, and offline TDT transcription is
executed at `finalize()` via `parakeet_capi_transcribe_pcm_batch_json_lang` (`decoder=2`).

- Rejected on gRPC `Transcribe` stream with `INVALID_ARGUMENT` (`streaming_capable=False`).
- Accessible via batch HTTP endpoint `POST /v1/audio/transcriptions`.
- Mid-call worker rotation is unconditionally disabled in `CallSession._should_start_rotation`.
- GGUF model: `mudler/parakeet-cpp-gguf` -> `tdt-0.6b-v3-q8_0.gguf` (940.7 MB, sha256 `4d69a4a6683f4f2d952bad794c1357ca6eb628027695b4699c5a9ad4cd07d757`).

## Fourth engine: Nemotron-3.5-Transcribe-30B-A4B (speaker-attributed post-call transcripts, LS-19 & LS-20)

`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` diarizes AND transcribes in one model. It is
served **only** on `POST /v1/audio/diarization` (`model=nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`),
never on gRPC `Transcribe` or plain `/v1/audio/transcriptions`. Why, from LS-19's 20-meeting
NOTSOFAR-1 benchmark (homesrv3, RTX 3090): cpWER **0.295 vs 0.456** and DER **0.054 vs 0.133**
against pyannote + parakeet-tdt, but no plain-WER gain over parakeet-tdt (0.324 vs 0.308) at ~20x
the VRAM. Plain and live ASR stay on parakeet. Default diarization model is still pyannote; switching
my-meeting-notes is a config change (`model=` / `diarization_model`).

**Pieces.**
- `live_stt/nemotron.py` -- `NemotronService` (process-wide singleton, `get_service()`): the
  `nemo-speech serve` sidecar on 127.0.0.1 (states unloaded/loading/ready/busy), the job queue,
  preemption, the size-tier table and the duration plan. Modelled on `TTSWorkerManager`.
- `live_stt/nemotron_seams.py` -- pure: parse words/turns from a response, overlap-vote seams,
  build the house JSON.
- Runtime backends (`live_stt/backends/registry.py`): NeMo-Speech.cpp **v0.3.0** ships two
  user-selectable flavors under engine `nemo_speech`:
  - `nemo_speech:cuda` -- `nemo-speech-0.3.0-linux-x86_64-cuda.tar.gz` (sha256 `eca00a1f…5917`).
    Requires NVIDIA GPU with compute capability >= 8.0 and >= 24 GB VRAM (`22,000 MiB`).
  - `nemo_speech:cpu` -- `nemo-speech-0.3.0-linux-x86_64-cpu.tar.gz` (sha256 `255f12b7…06e`, 9.6 MB).
    Targets x86-64-v3 (`avx2` required in `/proc/cpuinfo`); recommends >= `nemotron_cpu_ram_mb`
    (default `24,000` MiB) total RAM (warns on activation if lower, enforced against `MemAvailable`
    at request time).
  Install with `POST /api/backends/install {"engine":"nemo_speech","flavor":"cuda"|"cpu"}` then
  `POST /api/backends/activate`; the binary is `<install dir>/bin/nemo-speech`. `LSTT_NEMOTRON_BIN`
  overrides the binary path while keeping the active flavor (`cpu` or `cuda`, defaulting to `cuda`
  when only `LSTT_NEMOTRON_BIN` is set). Switching flavors while idle stops the sidecar immediately;
  switching while busy lets running jobs finish on the old flavor and loads the new flavor on the
  next job.
- Server-side hardware validation & admin error dialog (`live_stt/backends/installer.py`,
  `live_stt/admin_http.py`): `POST /api/backends/activate` runs `check_activation_support(engine,
  flavor, settings)` *before* flipping the active row in SQLite. On unsupported hardware (e.g.
  activating `nemo_speech:cuda` on a Quadro P1000 with compute capability 6.1 and 4096 MiB, or on a
  host without a GPU, or activating `nemo_speech:cpu` without AVX2), it returns HTTP `422` with
  `{"error": ..., "reason": "gpu_unsupported"|"no_gpu"|"cpu_missing_avx2", "details": {...},
  "suggestion": "Activate nemo_speech:cpu instead", "suggested_engine": "nemo_speech",
  "suggested_flavor": "cpu"}` and leaves the active flavor unchanged. `GET /api/backends` exposes
  `activatable: bool`, `unsupported_reason: str | null`, `reason`, `suggestion`, and `warning` on
  every registered entry so the Admin UI renders an "Unsupported on this host" badge with a tooltip
  while keeping the Activate button clickable (clicking opens `#backendErrorModal` with a one-click
  button to install/activate `nemo_speech:cpu`).
- Model: AtomicChat GGUF conversion (not gated) -- decoder `…-AD-IQ4_NL.gguf` (sha256 `0c47d4ab…45ad`)
  plus `…-Encoder-F16.gguf` (sha256 `4221029c…7ba2`) in `models_dir` (or `LSTT_NEMOTRON_MODELS_DIR`);
  `scripts/fetch_model.sh nemotron-3.5-transcribe-30b-a4b nemotron-3.5-transcribe-30b-a4b-encoder`.
- Registry: `DiarizationModelSpec(engine="nemotron_transcribe", gated=False, requires_cuda=False,
  supports_num_speakers_hint=False, max_speakers_supported=8)`. `diarize_http.py` dispatches on the
  engine before any pyannote code runs; `words`/`num_speakers`/`device` are ignored for it.

**Prompting -- never the server's default.** Every request is `/v1/chat/completions` with the model
card's speaker instruction (`nemotron.SPEAKER_INSTRUCTION`) and `timestamp_granularities: ["word"]`
(`build_chat_payload` is the only request builder; a unit test pins it). On the spike, the server's
built-in prompt (`/v1/audio/transcriptions`) **silently invented 4 of 10 full-meeting transcripts
with HTTP 200**. A response with text but unaligned word timestamps (what 55 min produced) is a 502,
never returned as a transcript without speakers.

**Segments come from the model's own diarization turns, not from words.** `transcription.diarization_timestamps`
gives segment timing, unchanged; each word's text goes to the same-speaker turn covering it, else the
nearest same-speaker turn however far (only a speaker with no turn at all gets word-run segments).
Measured on the 20 benchmark responses (spike scorer, 10 ms frames, 0.25 s collar): turns as-is **DER
0.054**; word-run segments 0.186 (CTC word spans are tight, so speech between words counts as missed);
turns stretched to reach their words 0.499 (the first integrated version -- caught only by the real
run below); far words as their own segments 0.119. ~23% of turns carry no same-speaker word
(backchannels, overlapped speech whose words went to the other speaker) and keep **empty text** --
dropping them doubles DER (0.107). my-meeting-notes only rejects a response whose segments ALL lack
text. A `words` extension field carries the word-level attribution. Note this departs from the
ticket's "segments from consecutive same-speaker words", which would have failed its own DER gate.

**Profiles by duration and device** (24 GB CUDA tier + CPU tier; untested CUDA tiers in `TIERS` refuse with 503):

| profile | device | asr.salm / asr.backend settings | audio | concurrency | admission figure |
|---|---|---|---|---|---|
| short | cuda | 4 slots, `n_ctx_per_sequence` 8192, `max_context` 32768, `n_batch` 1024, `encoder_max_batch` 4, `mtp_draft` 0 | <= `nemotron_short_max_sec` (27 min; token cap ~29.4 min) | up to 4 jobs on one process | 22,200 MiB VRAM |
| long | cuda | 1 slot, 73728 context, `n_batch` 512, `encoder_max_batch` 1, `encoder_ahead_seconds` 600 | <= `nemotron_long_max_sec` (45 min) | 1, fresh process every request | 24,000 MiB VRAM |
| windowed (cuda) | cuda | long, per window | <= `max_call_sec` (150 min) | 1 | 24,000 MiB VRAM |
| cpu | cpu | 1 slot, `n_ctx_per_sequence` 32768, `max_context` 32768, `n_batch` 512, `encoder_max_batch` 1, `mtp_draft` 0, `asr.backend.threads` = `effective_cpu_threads` (default 16, capped at container/host CPU quota) | <= `nemotron_cpu_max_sec` (27 min) in one pass; > 27 min windowed at `min(nemotron_window_sec, nemotron_cpu_max_sec)` with `nemotron_window_overlap_sec` overlap | 1 | `nemotron_cpu_ram_mb` (24,000 MiB `MemAvailable`) |

On CUDA, 45 min is a **hard** single-pass limit: 50 min crashed the process (`CUDA error: out of memory`),
55 min lost word timestamps, 60 min crashed -- non-monotonic, so it is refused, never attempted.
On CPU (`PROFILE_CPU`), `max_context` is 32768 (~29.4 min token ceiling); a 30-min (1800 s) probe on
homesrv (`Ryzen 9 5900XT`, 16 threads) confirmed that `max_context: 32768` rejects 30 min with HTTP 400
(`audio and output need 33452 tokens, max_model_len is 32768`), whereas raising `max_context` to 73728
completes 30 min in 2395.3 s (`1.33x` realtime, 17.3 GiB anonymous RSS / 36.3 GiB total RSS including
model page cache) and would push a 45-min single pass to ~3600 s right into `nemo-speech serve`'s hard
`--read-timeout` / `--write-timeout` ceiling (`3600` s). Keeping `PROFILE_CPU` at 32768 context and
slicing recordings above `nemotron_cpu_max_sec` (`1620` s / 27 min) into overlapping windows with
overlap-vote seam stitching keeps per-window wall time (~30–36 min max) and memory (~17 GiB anon)
bounded well under the 3600 s sidecar socket timeout. Job timeout on CPU scales with audio length:
`nemotron_job_timeout_sec + nemotron_cpu_timeout_per_audio_sec * duration_sec` (default `1800 + 3.0 *
duration_sec`).

**Over single-pass max (45 min on CUDA, 27 min on CPU): overlap-vote seams.** Windows (`nemotron_window_sec`
on CUDA, `min(nemotron_window_sec, nemotron_cpu_max_sec)` on CPU) with `nemotron_window_overlap_sec`
(5-min default) overlap. Text and turns are cut at the overlap midpoint. Speakers: for each adjacent pair, words
both windows transcribed in the overlap are paired (same normalized text, centres within 0.6 s);
each pair votes (new local label -> global label); labels map one-to-one strongest vote first; an
unvoted label becomes a new speaker. A seam with fewer than `nemotron_seam_min_votes` (100) matched
words gets a `warnings` entry (scaled-down seam test: >=100 lost 0.011 cpWER, <100 lost 0.136). The
response's `seams` field lists each seam's time and vote count. Known blind spot: a speaker silent
through an overlap cannot be matched and becomes a new label.

**GPU / CPU sharing and admission.** On CUDA, the model needs essentially the whole card, which the normal rule
(`need + vram_reserve_pct` reserve, ~2.4 GB on 24 GB) would always refuse. `vram.admit_exclusive`:
free VRAM (reservation-aware, after reclaiming idle warm workers) must cover the profile figure plus
`nemotron_vram_margin_mb` (64; an idle 3090 shows ~24,115 MiB free). The sidecar holds that
reservation until it stops. A queued CUDA job only attempts a load while **no other GPU reservation
exists** (`vram.has_other_gpu_work`) -- it never reclaims under a live call. Any other GPU admission
can evict an IDLE sidecar (`stop_if_idle`, wired into `vram.reclaim_idle_workers`). On CPU, admission
checks `/proc/meminfo` `MemAvailable >= nemotron_cpu_ram_mb` (default 24,000 MiB) without touching
`vram.py`, and queued CPU jobs wait while any live gRPC call is active (`_active_live_calls > 0`).

**Live calls preempt running jobs (CUDA and CPU).** In `servicer.Transcribe`:
- On CUDA, an admission that fails while a Nemotron job is running or loading on CUDA calls
  `nemotron.preempt_and_admit`: the sidecar is SIGTERMed (exit ~0.7 s), the call waits for the VRAM
  to come back (`nemotron_preempt_wait_sec`) and is re-admitted; every running job goes back to the
  HEAD of the queue with its original audio and reruns from scratch (all windows).
- On CPU, every admitted live gRPC call increments `enter_live_call()` (decremented in `finally` via
  `leave_live_call()`) and, if a CPU Nemotron job is running or loading (`is_active_on("cpu")`), calls
  `preempt_cpu_for_live_call()` to SIGTERM the CPU sidecar immediately (~1.7 s exit) and re-queue the
  interrupted job at the head of the queue so the 16-thread batch job never starves live call latency.
  When the live call ends, the condition variable wakes the queue loop and the CPU job resumes.
Nothing else preempts: pyannote/tdt/whisper/TTS get the normal capacity rejection. The HTTP request
stays open throughout, bounded by the job timeout budget -> 503 with `Retry-After`
(`error.retry_after_sec`, sent as a header by `admin_http`). Starvation under sustained live-call
load is possible by design.

**Failures.** A compute-buffer OOM kills the sidecar: the in-flight request gets a retryable 503 and
`crashes_total`/`live_stt_nemotron_sidecar_events_total{event="crash"}` count it; the next request
loads a fresh process. Missing binary/models, no active `nemo_speech` backend, or unsupported hardware:
503 without `Retry-After`.

**Visibility.** `/api/stats["nemotron"]` (state, profile, device, threads, pid, tier, available/required
RAM on CPU or reserved VRAM on CUDA, queue depth, running jobs, loads/preemptions/requeues/crashes/timeouts);
requests also count under `/api/stats["diarization"]` (`DiarizationSessionTracker`) and in
`recent_requests` (kind `diarize`, `model (cpu)` or `model (cuda)`, outcome `ok|failed|timeout`, no
content). Prometheus: `live_stt_nemotron_{queue_depth,jobs_running,sidecar_state,preemptions_total,
requeues_total,sidecar_events_total,job_timeouts_total,low_vote_seams_total}`. The sidecar also shows
in the dashboard's warmed-workers table (`device: "cpu"|"cuda"`, `threads`) and the dedicated
Nemotron status card (`#nemotronStatusCard`).

**Tests.** `tests/test_nemotron.py` drives `tests/fakes/fake_nemo_speech.py` -- a real subprocess
speaking real HTTP, no binary/model/GPU -- covering both `nemo_speech:cuda` and `nemo_speech:cpu`
(`--device cpu`, `PROFILE_CPU`, `asr.backend.threads`, `--read-timeout 3600`, CPU RAM admission,
live-call CPU preemption + hold + resume, flavor switching while idle and while busy, and CPU
windowed seam stitching). `tests/test_admin_backends.py` covers `POST /api/backends/activate` 422
refusal on unsupported GPU (`gpu_unsupported`, `no_gpu`) and CPU (`cpu_missing_avx2`), low-RAM
warnings, and `GET /api/backends` `activatable`/`unsupported_reason` fields.

**Verified for real on homesrv3 (RTX 3090, 2026-11-02 & 2026-11-04) and homesrv (Quadro P1000 + Ryzen 9 5900XT, 2026-11-04):**

| host & check | result |
|---|---|
| homesrv3 (RTX 3090) 20-meeting CUDA benchmark (LS-19 AC1 gate: cpWER <= 0.31, DER <= 0.06) | **cpWER 0.295**, **DER 0.054** -- 20/20 HTTP 200, ~14 s per 6-min meeting warm (cold 21.9–22.2 s) |
| homesrv3 (RTX 3090) idle unload / eviction / crash recovery / live-call VRAM preemption / 45-min long / 65-min windowed (LS-19) | all passed (preemption admitted in 0.88 s; 45 min in 139.9 s; 65 min in 217.5 s with 366 seam votes) |
| homesrv3 (RTX 3090) live CPU <-> GPU flavor switching without restart (LS-20 AC4) | `POST /api/backends/activate` `cuda` -> `MTG_32089` in 11.3 s warm (`--device cuda`, cpWER 0.327, DER 0.107) -> activate `cpu` (warm CUDA sidecar unloaded immediately) -> 60 s clip in 52.9 s (`--device cpu`) -> activate `cuda` (warm CPU sidecar unloaded immediately) -> 60 s clip in 11.1 s (`--device cuda`) |
| homesrv (Quadro P1000, cc 6.1, 4 GB + Ryzen 9 5900XT 16t) 3-meeting CPU benchmark (LS-20 spike) | **cpWER 0.274** (vs 0.284 on RTX 3090), **DER 0.062** (vs 0.065 on RTX 3090), speaker count identical in all 3 meetings, 0.85x–1.21x realtime (296 / 427 / 377 s), cgroup anon peak 16.9 GB |
| homesrv (Ryzen 9 5900XT 16t) end-to-end `POST /v1/audio/diarization` on `MTG_32089` + windowed seam check (LS-20 AC1 & AC5) | `POST /api/backends/install` & `activate` `nemo_speech:cpu` -> `MTG_32089` (358 s) HTTP 200 in 327.1 s (cold load + inference, `0.91x` realtime), **cpWER 0.315** (332/1054, vs 0.327 on RTX 3090), **DER 0.100** (vs 0.107 on RTX 3090), spk 6/5, 195 segments, 1061 words; 120 s windowed clip (two 75 s windows, 30 s overlap) HTTP 200 in 136.0 s with 1 seam at 60.0 s (**78 matched words**) |
| homesrv (Quadro P1000) `POST /api/backends/activate` `nemo_speech:cuda` refusal (LS-20 AC2 & AC3) | HTTP `422` (`reason: "gpu_unsupported"`, Quadro P1000 cc 6.1 / 4096 MiB < cc 8.0 / 22000 MiB, `suggestion: "Activate nemo_speech:cpu instead"`); active flavor stayed `nemo_speech:cpu`; `GET /api/backends` reported `activatable: false` on `cuda` and `true` on `cpu` |
| homesrv (Ryzen 9 5900XT 16t) 30-min & 45-min CPU probe (LS-20 AC5) | 30 min at 32k context -> HTTP 400 (33,452 tokens > 32,768); 30 min at 73k context -> HTTP 200 in 2395.3 s (`1.33x` realtime, 6150 words, 1260 turns, 17.3 GiB anon RSS / 36.3 GiB total RSS); >27 min (`nemotron_cpu_max_sec=1620s`) routed through windowed 32k-context overlap-vote seams |

The first CUDA preemption run took 5.37 s: a sidecar mid-request does not exit promptly on SIGTERM (an
idle one exits in ~0.7 s on GPU, ~1.7 s on CPU), so the 5 s grace ran out before SIGKILL. Preemption now uses a 0.5 s grace
(`PREEMPT_TERM_GRACE_SEC`), and the fake server defers SIGTERM while busy so the unit test keeps that
honest. The 45/65-min files are concatenations of different NOTSOFAR-1 meetings (28 and 44 true
speakers, far over the model's 8 labels), so their cpWER/DER say nothing about long-meeting quality;
they prove the length handling and seam mechanics only.

**Not validated:** telephony (8 kHz) audio -- required before any phone-call use; real two-person
calls; seam matching on real long meetings with ground truth (the 65-min check above is a
concatenation of short meetings); 45 min on CUDA while anything else holds VRAM (will not fit); CUDA tiers other
than 24 GB / IQ4_NL; v0.3.0 lacks `asr.salm.n_cpu_moe`/`batched`.

## Expressive & Multi-Speaker GPU TTS (LS-21)

Expands `live-stt`'s TTS subsystem beyond Kokoro-82M (`kokoro-82m-v1`) and Piper (`piper-en-us`)
with **6 open-weights GPU TTS engines** targeting `homesrv3` (RTX 3090 24 GB VRAM, `sm_86`) plus a
native multi-speaker dialogue endpoint (`POST /v1/audio/speech/dialogue`), while keeping Kokoro and
Piper untouched on smaller hosts like `homesrv` (4 GB Quadro P1000, `sm_61`).

- **Two tiers (`live_stt/tts_models.py`):**
  - **Tier 1 — Expressive single-turn (`POST /v1/audio/speech`):** `orpheus-3b` (`orpheus`, Canopy
    Labs Llama-3B + SNAC 24 kHz, paralinguistic tags `<laugh>`/`<chuckle>`/`<sigh>`/`<gasp>`),
    `qwen3-tts-1.7b` (`qwen3_tts`, CustomVoice presets + natural-language `instructions` + Base 3 s
    zero-shot cloning), `chatterbox` (`chatterbox`, Resemble AI MIT multilingual + ~10 s zero-shot
    cloning). Keeps `/v1/audio/speech` OpenAI-compatible (adds optional `instructions` & `language`,
    plus `X-Audio-Duration-Ms` header on non-streaming responses and progressive `read1()` 16-bit
    aligned streaming).
  - **Tier 2 — Native multi-speaker dialogue (`POST /v1/audio/speech/dialogue`):** `dia-1.6b`
    (`dia`, 44.1 kHz, 2 speakers, `(laughs)`/`(sighs)`, non-exclusive VRAM), `moss-ttsd-8b`
    (`moss_ttsd`, OpenMOSS v1.0 8B, up to 5 speakers, **exclusive VRAM + live-call preemption**),
    `vibevoice-7b` (`vibevoice`, Microsoft VibeVoice 7B, up to 4 speakers, chapter-chunked,
    **exclusive VRAM + live-call preemption**). **Microsoft VibeVoice 1.5B is intentionally skipped
    and explicitly refused** in `VibeVoicePlugin.load()` due to BGM hallucination and drift quirks.
- **Isolated per-engine venvs (`live_stt/backends/registry.py`, `installer.py`, `requirements-tts-*.txt`):**
  All 6 GPU TTS engines are registered as `source="python_venv"`, `flavor="cuda"`, `category="tts"`,
  `auto_upgrade=False` (opt-in — `upgrade_checker.py` reports `skipped_opt_in` until manually
  installed so small hosts never auto-download multi-GB CUDA stacks; already-installed opt-in
  backends still upgrade on version bumps). Pinned `requirements-tts-*.txt` files are copied into
  the `runtime` Docker stage and installed into `/app/data/backends/<engine>/cuda/<version>/venv/`
  using `live_stt/torch_index.py` CUDA wheel indexes.
- **Shared sidecar server & lifecycle (`live_stt/tts_sidecar_server.py`, `live_stt/tts_sidecar.py`,
  `live_stt/tts_plugins/`):** Each engine runs as an out-of-process loopback HTTP sidecar launched
  via its activated `<path>/venv/bin/python` (loading the plugin by file path so host packages never
  leak). Lazy load on first request, warm reuse across requests, configurable idle unload
  (`tts_sidecar_idle_timeout_sec`, default 300 s), and `vram.reclaim_idle_workers()` eviction when
  idle. Idle sidecars release their `vram.Admission` reservation on `busy -> ready` so they never
  falsely block `vram.has_other_gpu_work()`.
- **VRAM admission & live-call preemption:**
  - Non-exclusive GPU engines (`orpheus-3b`, `qwen3-tts-1.7b`, `chatterbox`, `dia-1.6b`) use
    `vram.admit()` and fail fast on over-budget bursts with HTTP `503` + `Retry-After` (never CUDA
    OOM).
  - Exclusive-VRAM engines (`moss-ttsd-8b`, `vibevoice-7b`) use `vram.admit_exclusive()` + FIFO
    queue + `vram.has_other_gpu_work()`. Incoming live gRPC ASR calls in `live_stt/servicer.py` call
    `tts_sidecar.preempt_and_admit()`: a busy/loading exclusive sidecar is killed via process-group
    `SIGTERM` (`PREEMPT_TERM_GRACE_SEC = 0.5 s`) -> `SIGKILL` (`< 3 s` VRAM return), the live call
    is admitted, and the interrupted dialogue job re-queues at the head of the queue (or returns
    `503` + `Retry-After` if its deadline expires).
- **LS-20 hardware-gated activation:** `installer.check_activation_support()` checks `min_compute_cap`
  (`>= 8.0`) and `min_vram_mb` on `POST /api/backends/activate` and `POST /api/tts-engines/activate`.
  Unsupported hosts (e.g. `homesrv`'s 4 GB Quadro P1000 `sm_61` or CPU-only hosts) get HTTP `422`
  with `reason`, `details`, and a suggestion to use `kokoro-82m-v1` or `piper-en-us`.
- **Reference voice clips & read-only `/models` resilience (`live_stt/tts_voices.py`):** Scans
  `tts_voices_dir` -> `<models_dir>/tts-voices/` -> `<data_dir>/tts-voices/`, validating PCM WAV
  (0.5–30 s, <= 10 MiB) and optional `.json`/`.txt` transcripts. CRUD via `GET/POST/DELETE
  /api/tts-voices`, automatically surfaced in `GET /api/tts-engines` and `GET /v1/models` for
  cloning-capable models. Both `tts_voices` and `tts_sidecar` (`HF_HOME`) fall back cleanly to
  `/app/data/` when `/models` is mounted `:ro`. Helper scripts: `scripts/fetch_tts_model.sh` and
  `scripts/init_tts_voices.sh`.
- **Observability & privacy:** Unified discovery on `GET /api/tts-engines` and `GET /v1/models`
  exposes `id`, `installed`, `active`, `activatable`, `unsupported_reason`, `mode`, `max_speakers`,
  `voices[]`, `supports_instructions`, `supports_tags`, `vram_mb`, `exclusive_vram` (matching
  IQB `IN-96`). `/api/stats["tts"]` exposes `sidecars`, `queue_depth`, `preemptions_total`, and a
  20-entry usage-only `recent_requests` ring (no user text/prompts). `live_stt/recent_requests.py`
  (`gpu-monitor` `/api/requests/recent` contract) is untouched. 9 new Prometheus metrics track
  sidecar state, VRAM, queue depth, preemptions, requeues, lifecycle events, synthesis latency,
  audio seconds, and RTF.

**Provisional RTX 3090 VRAM budgets (not yet calibrated on live `homesrv3` hardware):**

| model | engine | mode | max_speakers | exclusive_vram | min_vram_mb (LS-20) | provisional `measured_peak_vram_mb` |
|---|---|---|---|---|---|---|
| `orpheus-3b` | `orpheus` | `single` | 1 | `false` | 10,000 | 9,500 |
| `qwen3-tts-1.7b` | `qwen3_tts` | `single` | 1 | `false` | 8,000 | 7,000 |
| `chatterbox` | `chatterbox` | `single` | 1 | `false` | 8,000 | 6,500 |
| `dia-1.6b` | `dia` | `dialogue` | 2 | `false` | 8,000 | 7,500 |
| `moss-ttsd-8b` | `moss_ttsd` | `dialogue` | 5 | `true` | 22,000 | 22,000 |
| `vibevoice-7b` | `vibevoice` | `dialogue` | 4 | `true` | 20,000 | 20,000 |

**What IS verified (offline + Docker):** 639/639 unit & fake-sidecar tests in `./test.sh --docker`
(`tests/fakes/fake_tts_sidecar.py` driving real subprocesses over loopback HTTP), including lazy
load, warm PID reuse, streaming alignment, model switch, idle unload, `vram.reclaim_idle_workers()`,
non-exclusive burst `503` + `Retry-After`, exclusive FIFO queueing, stubborn-`SIGTERM` live-call
preemption (`< 3 s`) + head-of-queue requeue, crash recovery, LS-20 Quadro P1000 / 8 GB RTX 3070 /
24 GB RTX 3090 activation gating, reference voice CRUD + `:ro` `/models` fallback, privacy checks,
and `Dockerfile` `runtime` image build.

**What is NOT yet verified on live hardware:** Real `homesrv3` (RTX 3090) `pip install` of the 6
`requirements-tts-*.txt` venvs, real Hugging Face model weight downloads, real `nvidia-smi` peak
VRAM & RTF calibration for each engine (run `pytest -m gpu tests/test_tts_gpu_integration.py` on
`homesrv3` after deploying and update `measured_peak_vram_mb` in `live_stt/tts_models.py`), and
live `homesrv` Quadro P1000 container verification.

## parakeet.cpp: verified API facts and build gotchas found while building this

The submodule is pinned at a specific SHA (`.gitmodules` / `git -C worker/third_party/parakeet.cpp
rev-parse HEAD`, also baked into `version.txt` by `build.sh` as `parakeet_ref`). Treat the
following as true **at that pin**, not as permanent facts about the project:

- **`parakeet_capi.h`** (`include/`) is the real API: `parakeet_capi_load` / `_free`,
  `parakeet_capi_stream_begin[_lang]`, `parakeet_capi_stream_feed[_json]`,
  `parakeet_capi_stream_finalize[_json]`, `parakeet_capi_stream_free`, `parakeet_capi_last_error`.
  ABI v6 at the pinned SHA. `stream_feed_json`/`stream_finalize_json` are what this worker uses —
  never mix with the typed `drain_events` path on the same stream, they share one event queue.
- **`pk::set_num_threads(int)` and `pk::shutdown_backend()` have NO C-API equivalent**, and live in
  a **private** header: `src/ggml_graph.hpp`, not `include/`. This worker reaches into it anyway
  (`worker/main.cpp`'s `#include "ggml_graph.hpp"`, with an extra `target_include_directories`
  pointed at `parakeet.cpp/src` in `worker/CMakeLists.txt`) — this is **the decisive reason the
  worker is C++ and not a ctypes/purego binding**: those symbols are unreachable any other way.
  This is explicitly not part of upstream's public contract; a future pin bump that moves or
  removes this header breaks the build here, which is the point — a loud failure, not a silent one.
- **`parakeet.cpp`'s own `CMakeLists.txt` is not `add_subdirectory()`-safe.** It references
  `${CMAKE_SOURCE_DIR}/third_party` (for `dr_wav.h`) and
  `${CMAKE_SOURCE_DIR}/scripts/apply_ggml_patches.sh`, both assuming it is the top-level CMake
  project. `CMAKE_SOURCE_DIR` always resolves to the **outermost** project, so nesting it via
  `add_subdirectory` from another project (which is what a naive `worker/CMakeLists.txt` would do)
  **silently breaks the `dr_wav.h` include path** (a hard build failure) **and silently skips the
  ggml-patch step** (the `EXISTS` guard on the patch script just resolves to nothing and no-ops,
  with zero warning). Discovered by actually trying it, not by reading the docs. **Fix: build it
  standalone** (`scripts/build_worker.sh`'s first `cmake -S third_party/parakeet.cpp -B
  build-parakeet ...`), then have `worker/CMakeLists.txt` link against the resulting
  `libparakeet.a` as an `IMPORTED` target plus the ggml `.so`s, rather than nesting it.
- **`ggml` builds as shared libraries even when `PARAKEET_SHARED=OFF`.** `PARAKEET_SHARED` only
  controls whether `libparakeet.a`/`.so` itself is static or shared; ggml's own backend-registry
  architecture (`ggml-backend-reg.cpp`/`ggml-backend-dl.cpp`) builds `libggml.so`,
  `libggml-base.so`, `libggml-cpu.so` (and `libggml-cuda.so` on a CUDA build) regardless. The
  worker executable is statically linked against `libparakeet.a` but **dynamically** against these
  three (four with CUDA) — they must ship alongside the binary. `worker/CMakeLists.txt` sets
  `INSTALL_RPATH "$ORIGIN"` so the binary finds them **co-located in the same directory**, no
  `LD_LIBRARY_PATH` or `ldconfig` needed — the Dockerfile's `runtime` stage copies them there for
  exactly this reason. Locally (not in Docker), you still need `LD_LIBRARY_PATH` pointed at
  `worker/build-parakeet/third_party/ggml/src` since the binary isn't in that directory during
  native `./scripts/build_worker.sh` development — see `tests/worker_harness.py`.
- **`GGML_NATIVE=OFF` alone silently ships a scalar build.** It correctly disables `-march=native`
  (needed for a portable image — the dev host that builds it is not the deployment target), but
  without *also* setting `GGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON` explicitly, you lose 2-4x
  throughput with **zero visible symptom other than a mediocre RTF months later**. Verified this
  is set correctly at build time (`cmake` configure output lists the exact compiler flags per
  backend variant) and at runtime — see next point.
- **Checking ISA features at runtime: use ggml's real API, not preprocessor macros.** The first
  version of `ggml_feature_string()` in `main.cpp` checked `__AVX2__`/`__FMA__`/`__F16C__` — which
  only reflects how *that translation unit* (`main.cpp`) was compiled, not how ggml-cpu's sources
  were (they get per-file `-mavx2` etc from ggml's own CMake, main.cpp does not). This reported
  `"scalar"` for a build that was, provably, AVX2 — caught by actually running it. Fixed by calling
  `ggml_cpu_has_avx2()`/`_fma()`/`_f16c()` from the public `<ggml-cpu.h>`, which query the actually
  loaded backend. `Ready.ggml_features` and `ServerInfoResponse.ggml_cpu_features` exist
  specifically so this class of bug is visible in one request instead of six months of bad RTF —
  don't regress the check back to compile-time macros.
- **`parakeet-cli --stream` is not a model to copy for real streaming.** It calls
  `pk::run_stream_over_pcm()`, which processes a whole clip in one pass (`src/streaming.hpp`
  documents this explicitly) — a simulation over a complete file, not incremental feeding. Only
  the C API `parakeet_capi_stream_feed[_json]` is genuinely incremental; this worker uses that
  exclusively.
- **`ctx->last_error` is an unsynchronized `std::string` mutation** inside the library
  (`parakeet_capi_stream_feed` clears/sets it outside any lock). Irrelevant here by construction:
  one worker process holds exactly one `ctx` and one thread ever touches it, so there is no
  concurrent access to race on. If a future change ever puts two sessions in one process (it
  shouldn't — see "Concurrency" below), this reappears and needs a mutex around every individual C
  call, held across the call and the subsequent `last_error` read, never across a session's
  lifetime (this is the pattern LocalAI's Go backend uses for the same reason).
- **Global compute mutex**: `src/ggml_graph.cpp` holds a process-global `std::mutex
  g_backend_mutex` for the *entire* `run_graph()` compute — all inference in a process is
  serialized. This is the reason concurrency scales by **process**, not thread: one worker per
  call, full stop, not "a few sessions per worker to save memory."

## IPC protocol (worker <-> front door)

Fixed-fd `socketpair(AF_UNIX, SOCK_STREAM)` on fd 3. Wire shape and frame types are defined once,
in two places that must stay in sync: `live_stt/framing.py` (Python) and `worker/framing.hpp`/`.cpp`
(C++). See either docstring for the byte layout (`u32 length_le | u8 type | payload`).

**Subprocess fd-passing gotcha, confirmed empirically while building this (see git history around
`tests/worker_harness.py` / `scripts/smoke_worker.py`):** to hand the worker a fixed fd 3, you
`os.dup2(child_sock.fileno(), 3)` inside `preexec_fn`. That is necessary but **not sufficient** —
Python's `subprocess.Popen` close-fds pass runs **after** `preexec_fn`, and it only spares fds
listed in `pass_fds`. A dup2 target created *inside* `preexec_fn` is not automatically exempted, so
if `3` isn't *also* listed in `pass_fds`, the close-fds pass immediately closes the very fd you just
created, and the worker sees `EBADF` on fd 3 (observed as an immediate `ConnectionResetError` on the
parent's next `recv`, or the worker exiting with code 1 having never blocked on the CONFIG read at
all). **Fix:** `pass_fds=(child_sock.fileno(), 3)` — list both the real fd and the target number.
This bit both `scripts/smoke_worker.py` and the debug session that found it; the real
`live_stt/worker.py` (Phase 2) must do this correctly too, and should have a unit test pinning it
(a fake worker script that just echoes what fd it received on, run via the real spawn path).

## Audio boundary

Client-side conversion, one canonical wire format. The service accepts **16kHz mono int16 LE
only**; `live_stt/client/telephony.py` (µ-law/A-law LUT decode + `soxr` 8k→16k resample) ships from
this repo so telephony apps import it rather than reinventing it. LUTs are verified byte-for-byte
against `audioop-lts`'s reference implementation for all 256 codes (`tests/test_telephony.py`,
golden vectors in `tests/fixtures/{ulaw,alaw}_lut_golden.json`) — `audioop` itself was removed by
PEP 594 in Python 3.13 (this host runs 3.14; `import audioop` fails), which is why the LUT approach
exists at all rather than depending on it.

int16→float32 conversion happens **exactly once**, in `worker/pcm.hpp`, immediately before
`stream_feed_json` — float32 never appears on any wire in this service.

## Concurrency and capacity

One worker process per call generation, unconditionally — not "a few sessions per worker." This
single decision makes four separate hazards structurally impossible at once: the `last_error` race
(one thread, one ctx), the global-mutex ceiling (never contended), a CUDA `abort()`'s blast radius
(one call), and the #63 leak (bounded by, and fully reclaimed by, killing one call's worth of
state). Target is 3-8 concurrent calls per instance — needs a ~20-core box; **this repo's dev host
is 6 cores and sustains ~1-2 concurrent streams, functional testing only, never a capacity signal.**

**gRPC gotcha found while testing admission rejection** (`tests/test_servicer.py`): if a client
keeps writing request messages on a bidi stream immediately after the server has decided to
`abort()` it (our `RESOURCE_EXHAUSTED` check runs before reading a single message, so this is
easy to hit), the client can occasionally observe a generic `INTERNAL`/`"Internal error from
Core"` instead of the intended status — a client-still-writing-vs-server-aborting race at the
grpc-core transport level, not a servicer bug. A real client that stops writing as soon as it
sees the RPC end (rather than pipelining further messages regardless) won't hit this. Worth
knowing if a future client implementation pipelines aggressively.

**gRPC + fork() crash, found under container load, more severe than the above — mitigated, not
just a test nuisance.** grpc-core's default `epoll1` polling engine has a fork-safety bug:
`WorkerHandle.spawn()`'s `subprocess.Popen` calls `fork()`, and doing that from a process that also
runs a live `grpc.aio.server()` (i.e. **every worker spawn in this entire service** — every call,
every rotation, every crash recovery) can hit `F ... ev_epoll1_linux.cc:1121] Check failed:
next_worker->state == KICKED` and abort the **whole process**, not just the spawn attempt. Reproduced
intermittently (roughly 1-in-8 to 1-in-12 runs) in `tests/test_servicer.py` under
`docker run`, essentially never natively — container CPU scheduling makes the race window easier to
hit, but the hazard is not container-specific; production hits the identical fork pattern on every
single call. `pass_fds` (required for the socketpair fd-passing scheme) unconditionally disables
Python's safer `posix_spawn` path regardless of `preexec_fn`, so this could not be avoided by
trimming what runs in the preexec hook. **Fix, verified 20/20 clean under the same stress that
reproduced it 1-in-8: `GRPC_POLL_STRATEGY=poll`**, set as a Dockerfile `ENV` on the common ancestor
of `runtime`/`test-unit`/`test-integration` (so nothing can run without it) and via
`tests/conftest.py`'s `pytest_configure` for native/ad-hoc runs (must be set before grpc-core's
first channel/server in the process — it picks its polling engine once and caches the choice, so a
per-test fixture is too late). Isolated by testing each independently:
`GRPC_ENABLE_FORK_SUPPORT=1` alone does **not** fix it; switching off `epoll1` is what matters.
Also observed once, not reproduced (5/5 clean retries immediately after): a client's first message
on a freshly-restarted container's first-ever connection got a generic `INTERNAL`/`"Internal error
from Core"` on its own `SendMessageOperation` — plausibly a separate, benign first-connection
warm-up transient, not chased further since a real client already needs to retry on `INTERNAL`
regardless (see the failure semantics elsewhere in this file).

## Conventions

House conventions, mirrored from `~/src/my-meeting-notes`: flat top-level package (no `src/`
layout), `requirements.txt` with a reason comment on every non-obvious pin, `pyproject.toml` holds
only `[tool.pytest.ini_options]`, stdlib `logging` + `dictConfig` under a namespaced
non-propagating root logger (`stt`, not `mmn`), Python-urllib `HEALTHCHECK` (no curl in the image),
`build.sh`/`test.sh` with the same flag shapes, `version.txt` baked at build time (`hash`,
`timestamp`, plus `parakeet_ref` — the upstream SHA, since `PARAKEET_VERSION` is frozen at `0.0.1`
upstream and the SHA is the only real version signal for the vendored engine — and, since the
whisper.cpp addition, `whisper_ref` alongside it, same reasoning. `whisper_ref` is only readable
via `version.txt`/`live_stt/__about__.py::info()` today, unlike `parakeet_ref` — it is **not**
threaded through `GetServerInfo`/the admin dashboard/Prometheus labels, all three of which are
baked into the `ServerInfoResponse` proto message and would need regenerating to add a fourth
field; extend those the same way `parakeet_ref` is wired in if this ever needs to be visible at
runtime, not just baked into the image).

Protobuf stubs are **generated, not checked in** (`live_stt/pb/`, gitignored;
`scripts/gen_proto.sh` regenerates, invoked by `test.sh`/`build.sh`/the Dockerfile). The generated
`*_grpc.py` imports its sibling `pb2` module via the proto package path
(`from livestt.v1 import asr_pb2`), not a relative import — `gen_proto.sh` handles this by writing
a `sys.path`-inserting `__init__.py` and touching `__init__.py` in the generated package dirs; see
that script's comment if this ever breaks.

Tests: flat `tests/test_*.py` + `conftest.py` + `fixtures/`, `pytest` markers `integration`
(house-standard, verbatim), `model` (needs `LSTT_MODEL_PATH`/`./models`), `slow`, `gpu`. Unit tests
must never touch the network, a real model, or the worker binary — `tests/conftest.py`'s autouse
fixture enforces this by pointing model-ish env vars at nonexistent paths, and the Docker
`test-unit` target ships no worker binary and no model at all, so an accidentally-integration-shaped
"unit" test fails the build loudly instead of silently passing against the real thing.
`tests/worker_harness.py` / `scripts/smoke_worker.py` are the reusable pieces for driving the real
binary from Python in integration tests — see the fd-passing gotcha above before touching either.
`worker_harness.py`'s `WorkerHandle` is now parameterized (`worker_bin`/`ggml_lib_dir`, both
optional, defaulting to the original parakeet binary/lib-dir for backward compatibility) so
`tests/test_capi_smoke_whisper.py` can drive `live_stt_worker_whisper` the same way
`test_capi_smoke.py` drives the parakeet binary — needs `LSTT_WHISPER_MODEL_PATH`/a fetched whisper
`.bin` the same way the parakeet test needs `LSTT_MODEL_PATH`/a fetched GGUF.

## Ops notes

- **Do not route gRPC through Traefik on `web-secure`.** (Not yet verified against *this* host's
  `traefik-proxy` config in this session — carried over from the design phase; re-check
  `traefik-proxy/docker-compose.yml`'s `respondingTimeouts` before wiring up compose.) If it still
  matches what was found during design, `writeTimeout=600s` on that entrypoint would silently
  truncate every call at 10 minutes; `readTimeout=0`/`idleTimeout=0` is not sufficient on its own.
  Dial the service directly on `home-net`; put Traefik on the admin/metrics port only, or add a
  dedicated gRPC entrypoint with all three timeouts at 0 plus `loadbalancer.server.scheme=h2c`.
- **`home-net` (hyphen) is the real docker network on this host**, not `home_net` (underscore, which
  appears in one bootstrap script but doesn't exist as an actual network here).
- **The GPU box is 10.100.0.50, and its hardware was WRONG in earlier drafts of this file — verified
  for real via `nvidia-smi` over SSH, not inferred.** It is one **NVIDIA GeForce RTX 3090 (24GB,
  Ampere, sm_86)**, driver 595.84 / CUDA 13.2, `nvidia-container-toolkit` present and
  `docker info` reports the `nvidia` runtime registered. Earlier speculation about an RTX 5090
  (Blackwell, sm_120) came from an unrelated repo's Best Buy stock-tracker (`check-gpu-cli`) and
  was never actually checked against the real box — a reminder that circumstantial evidence in
  someone's unrelated tooling is not verification. **`CMAKE_CUDA_ARCHITECTURES` must be `86`, not
  `120` or `90;120`** — those targets would silently fail to run (or need PTX JIT with startup
  latency, if they run at all) on this actual card. That box is also a **shared home server**: 60+
  containers, 32 cores, 121GB RAM (often only ~15GB "available"), and the GPU already has another
  tenant using ~6GB VRAM plus LocalAI on the same card — `LSTT_VRAM_PER_WORKER_MB`/
  `LSTT_VRAM_RESERVE_MB` (`live_stt/gpu.py`, `live_stt/config.py`) exist because of this, not as a
  generic best practice.
- CUDA Dockerfile targets (`parakeet-build-cuda`, `worker-build-cuda`, `runtime-cuda`) exist and
  build cleanly from scratch, verified both on the driverless dev host (6 cores, ~469s for the
  parakeet CUDA stage alone) and on 10.100.0.50 itself (32 cores, faster) — compiling needs only the
  CUDA toolkit, not a real device/driver. **Found and fixed while building them: a Docker BuildKit cache
  mount collision** — `parakeet-build` and `parakeet-build-cuda` both used
  `--mount=type=cache,target=/build` with no explicit `id=`, which is scoped by target path alone
  and can collide with an UNRELATED Dockerfile elsewhere on the same host also using `/build`. That
  leaked a stale `CMakeCache.txt` in from a plain `ubuntu:24.04` context (gcc-14 default) into this
  image (gcc-13 only, per the `nvidia/cuda:12.8.1-devel-ubuntu24.04` base), producing a baffling
  `No rule to make target '/usr/lib/gcc/x86_64-linux-gnu/14/libgomp.so'` link failure that had
  nothing to do with CUDA at all. Fixed by giving each stage's cache mount a unique `id=`. **Also
  found: `scripts/build_worker.sh`'s `--cuda` flag had a latent, never-executed shell bug** —
  `-DCMAKE_CUDA_ARCHITECTURES=90;120` unquoted, where the shell would have parsed the `;` as a
  command separator and broken the script the first time anyone actually ran it.
- **Three more CUDA build bugs, each found only by actually building the chain end to end** (all
  three fixed; none would have been caught by reading the code, and each one hid behind the previous
  one):
  - **`libggml-cuda.so*` was never copied out of `parakeet-build-cuda` at all.** The `cp -a
    .../ggml/src/libggml*.so* /out/lib/` glob does not match it, because unlike `libggml-cpu.so`
    (directly in `third_party/ggml/src/`) the CUDA backend builds **one directory deeper**, at
    `third_party/ggml/src/ggml-cuda/libggml-cuda.so*`. The failure mode is the nasty part: that
    stage still *succeeded*, with a plausible-looking 3-lib `/out/lib`, and broke the **next** stage
    instead — `worker-build-cuda` failing at link time with `undefined reference to
    'ggml_backend_cuda_reg'`. Fixed with a second explicit `cp -a .../ggml-cuda/libggml-cuda.so*
    /out/lib/`.
  - **`worker/CMakeLists.txt`'s CUDA comment was wrong, and the fix uncovered a second link
    error.** The comment claimed ggml's backend registry `dlopen`s `libggml-cuda.so` by soname at
    runtime and so "is never a direct link-time symbol dependency" — disproven by testing:
    `ggml-backend-reg.cpp` is compiled into `libggml.so` with a **direct** (non-weak, non-`dlsym`)
    reference to `ggml_backend_cuda_reg()` whenever the ggml build had CUDA enabled. A shared
    library tolerates that unresolved at *its* link; our executable does not — so omitting
    `target_link_libraries(live_stt_worker PRIVATE ${GGML_CUDA_LIB})` is a hard link error, not a
    co-location nicety. Linking it then surfaced `libggml-cuda.so: undefined reference to
    'cuMemCreate'` (also `cuDeviceGet`, `cuMemAddressReserve`, …) — CUDA **Driver** API symbols
    living in `libcuda.so.1`, shipped by the NVIDIA *driver*, which does not exist on a driverless
    build host. Fixed with `find_package(CUDAToolkit REQUIRED)` +
    `target_link_libraries(live_stt_worker PRIVATE CUDA::cuda_driver)`, which resolves to the
    toolkit's link-time **stub** (`/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs/libcuda.so`,
    located with `find / -iname 'libcuda.so*'` inside the devel image) when no driver is present,
    and to the real `libcuda.so.1` at container run time on the GPU box.
  - **`$ORIGIN` rpath is not enough on CUDA: RUNPATH is not transitively inherited.** After the
    above two fixes the `runtime-cuda` binary still failed at **runtime** — `ldd` showing
    `libggml-cuda.so.0 => not found` with the file sitting right beside the binary in
    `/app/worker/`. Cause: `libggml.so.0` (built by ggml's own separate CMake during
    `parakeet-build-cuda`) has a **hardcoded RUNPATH baked in at its own build time** pointing at
    the build cache-mount path (`/build/parakeet/third_party/ggml/src:.../ggml-cuda`) — correct
    there, meaningless in the final image. And RUNPATH (the modern default, unlike old-style RPATH)
    is **not** searched for a dependency's own dependencies: the worker binary's `$ORIGIN` RUNPATH
    resolves only *its* direct `NEEDED` entries, not the ones `libggml.so.0` declares. This class
    of bug is **CUDA-specific** — the CPU-only `libggml.so` has no CUDA backend to need, so it never
    arises there, which is exactly why the `runtime` stage's `$ORIGIN` verification did not predict
    it. Fixed with `ENV LD_LIBRARY_PATH=/app/worker` on the `runtime-cuda` stage —
    `LD_LIBRARY_PATH`, unlike RUNPATH, *is* searched transitively for all dependencies regardless of
    RUNPATH scoping. Verified by `ldd` before and after: afterwards everything resolves except
    `libcuda.so.1`, which correctly stays "not found" on the driverless dev host and resolves under
    `docker run --gpus all` on 10.100.0.50 (confirmed there).

## Implementation phases (see the original plan for full detail)

0. **Skeleton + first light — DONE.** Worker builds and runs against a real model; gRPC/health/
   reflection/GetServerInfo work; `test-unit` Docker target builds.
1. **Measure before designing the pool — DONE.** `tools/leak_curve.py` (CPU; CUDA re-run done in
   Phase 5, 300s, plateau found — not yet pinned by a test), `tools/thread_sweep.py`, the
   telephony-band WER penalty test — all three run for real, with recorded numbers and permanent
   regression tests. See "Phase 1 measurements" above.
2. **Minimal end-to-end, one generation, no rotation — DONE.** `live_stt/session.py`,
   `live_stt/worker.py`, `servicer.Transcribe` wired to a single worker. Proven via a real gRPC
   client through a real worker and model (`scripts/e2e_grpc_smoke.py`) and via
   `tests/test_session.py`/`tests/test_servicer.py` against the fake worker.
3. **Survive the call — implemented, but see "Serious open risk" at the top of this file before
   trusting it.** The overlapped-rotation state machine, `boundary.py` dedup wired in for real,
   reserve-aware admission (`live_stt/admission.py`'s `WorkerBudget`), and crash recovery are all
   built directly into `live_stt/session.py` (no separate `pool/supervisor.py` — the rotation logic
   turned out to belong with the call it rotates, not a standalone pool manager) and pass 6/6 tests
   against the fake worker. What's NOT proven safe: what happens when a real rotation or crash
   recovery lands a fresh stream on a "bad" starting offset — measured at ~1% incidence, not a
   theoretical edge case. The drift watchdog (`behind_sec`, the AudioRing backpressure design) was
   never built — see the "Not yet built" note above.
4. **Production shape — mostly done.** `docker-compose.yml`, `metrics.py`, `redaction.py`, and a
   real graceful-drain SIGTERM handler are built and verified end-to-end (see above). Not done:
   Prometheus scrape-job/Grafana dashboard artifacts (the `/metrics` endpoint itself works and was
   verified to parse; wiring it into the estate's existing `prom/prometheus` instance is a
   deploy-time step, not a code change, and hasn't been done), and in-band `Warning{SERVER_DRAINING}`
   notification to an already-open stream (see above).
5. **GPU and multilingual — mostly done on real hardware, but three loose ends before trusting it
   in production.** The CUDA build chain (`runtime-cuda`, `docker-compose.gpu.yml`) builds clean
   after three real bugs found by building it (see "Ops notes"); real transcription, Gate A
   (plateau, not a linear leak), the nemotron `stream_begin_lang` path (zero EOU events, confirmed),
   and `gpu.free_vram_mb()` against the real driver (`17655`, matching `nvidia-smi`) are all
   verified for real on the RTX 3090 — details in the Phase 5 entry above. Loose ends: (a) VRAM
   admission's **reject** branch is untested for real (deliberately — shared box, LocalAI on the
   same card) and `vram_per_worker_mb`/`vram_reserve_mb` remain uncalibrated guesses; (b) the CUDA
   Gate A run is 300s, interactive, unpromoted to a committed artifact or a regression pin — a 600s
   re-run is owed before trusting long CUDA calls without rotation; (c) CUDA graph capture appears
   to re-warm per ~160ms chunk (cost unmeasured) and the `LSTT_CUDA_GRAPHS=0` escape hatch is not
   implemented. Not started at all: a VAD to synthesize turn boundaries for the no-`<EOU>` model.
6. **whisper.cpp, a second batch-only engine — CPU AND CUDA, both built and verified for real
   (CUDA on the actual RTX 3090), not yet deployed anywhere.** See "Second engine: whisper.cpp" and
   its "GPU (CUDA) follow-up" subsection above for the full writeup: real submodule, real second
   worker binary, real `docker build --target runtime`/`runtime-cuda`, real models transcribing real
   speech correctly through the real compiled binaries on both backends (CUDA confirmed via actual
   `ggml_cuda_init`/`whisper_backend_init_gpu: using CUDA0 backend` log lines on 10.100.0.50, not
   assumed from a clean compile), the `streaming_capable` gRPC-reject/HTTP-accept gate and the
   rotation-disable correctness fix both covered by real tests, a pre-existing HTTP-endpoint
   VRAM-admission gap found and fixed along the way, full existing unit suite unaffected. Not done:
   a Gate-B-style thread sweep for `n_threads_whisper`, independent verification of the three
   whisper sizes that weren't directly smoke-tested on either backend (`small`/`medium`/
   `large-v3-q5_0` — same code path as the ones that were, not itself proof), GPU verification of
   `large-v3-turbo` specifically (only `base.en` was run on the real GPU, for scp/bandwidth
   practicality), whisper-specific VRAM measurement/calibration, and any actual deployment (built
   and verified locally/via a one-off manual GPU check; nothing pushed to a registry, added to
   `docker-compose.yml`, or run as part of the real compose stack on a real host).
