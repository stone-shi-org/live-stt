"""HTTP surface for Text-to-Speech (TTS):

- ``POST /v1/audio/speech`` -- OpenAI Audio Speech API compatible single-turn
  endpoint (Kokoro, Piper, Orpheus 3B, Qwen3-TTS 1.7B, Chatterbox), with
  optional ``instructions`` and ``language`` fields.
- ``POST /v1/audio/speech/dialogue`` -- Native multi-speaker dialogue endpoint
  (Dia 1.6B, MOSS-TTSD v1.0 8B, Microsoft VibeVoice 7B) returning audio bytes
  with ``X-Audio-Duration-Ms`` and clean ``503`` + ``Retry-After`` on
  preemption/timeout/VRAM-busy.

Wired into ``live_stt/admin_http.py``'s existing ``ThreadingHTTPServer``.
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterator
from urllib.parse import parse_qs

from live_stt import metrics, tts, tts_models, tts_sidecar, tts_voices, vram
from live_stt.config import Settings
from live_stt.logging_config import get_logger
from live_stt.recent_requests import RecentRequests, bounded_voice, get_recent_requests
from live_stt.tts import TTSBadRequestError, TTSError, TTSUnavailableError
from live_stt.tts_sessions import TTSSessionTracker
from live_stt.tts_sidecar import (
    TTSSidecarBadRequest,
    TTSSidecarError,
    TTSSidecarVramBusy,
)

logger = get_logger("tts_http")

SPEECH_PATH = "/v1/audio/speech"
DIALOGUE_PATH = "/v1/audio/speech/dialogue"
_DIALOGUE_FORMATS = frozenset({"mp3", "wav", "pcm"})


def _parse_request_payload(content_type: str, body: bytes) -> dict:
    """Parse JSON or form-encoded request body."""
    if not body:
        return {}

    ct = content_type.lower()
    if "application/json" in ct or not ct:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception as exc:
            raise TTSBadRequestError(f"invalid JSON request body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise TTSBadRequestError("request JSON body must be an object")
        return parsed
    elif "application/x-www-form-urlencoded" in ct:
        try:
            parsed = parse_qs(body.decode("utf-8"))
            return {k: v[0] if len(v) == 1 else v for k, v in parsed.items()}
        except Exception as exc:
            raise TTSBadRequestError(f"invalid form request body: {exc}") from exc
    else:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception:
            raise TTSBadRequestError(f"unsupported content type: {content_type!r}")
        if not isinstance(parsed, dict):
            raise TTSBadRequestError("request JSON body must be an object")
        return parsed


def _content_type_for_format(response_format: str) -> str:
    fmt = response_format.lower().strip()
    if fmt == "mp3":
        return "audio/mpeg"
    return f"audio/{fmt}"


def _sidecar_error_response(exc: TTSSidecarError) -> tuple[int, bytes, str, dict[str, str]]:
    headers: dict[str, str] = {}
    doc: dict[str, Any] = {"error": str(exc)}
    if exc.retry_after_sec is not None:
        headers["Retry-After"] = str(int(exc.retry_after_sec))
        doc["retry_after_sec"] = int(exc.retry_after_sec)
    return exc.status, json.dumps(doc).encode(), "application/json", headers


def handle_speech_request(
    *,
    content_type: str,
    body: bytes,
    settings: Settings,
    tracker: TTSSessionTracker,
    draining: bool = False,
    recent: RecentRequests | None = None,
) -> tuple[int, bytes | Iterator[bytes], str, dict[str, str]]:
    """Handle POST /v1/audio/speech.

    Returns ``(status_code, response_body_or_generator, content_type, headers_dict)``.
    """
    recent = recent or get_recent_requests()
    started_at = time.time()
    if draining:
        recent.record(kind="tts", outcome="draining", started_at=started_at)
        return 503, json.dumps({"error": "server is draining"}).encode(), "application/json", {"Retry-After": "15"}

    try:
        payload = _parse_request_payload(content_type, body)
    except TTSBadRequestError as exc:
        return 400, json.dumps({"error": str(exc)}).encode(), "application/json", {}

    text = payload.get("input") or payload.get("text")
    if not text or not str(text).strip():
        return 400, json.dumps({"error": "missing or empty required field 'input'"}).encode(), "application/json", {}

    text_str = str(text)
    model_key = payload.get("model") or settings.tts_model
    response_format = str(payload.get("response_format", "mp3") or "mp3")
    stream = payload.get("stream", False)
    if isinstance(stream, str):
        stream = stream.lower() in ("true", "1", "yes")
    raw_instructions = payload.get("instructions")
    if raw_instructions is not None and not isinstance(raw_instructions, str):
        return 400, json.dumps({"error": "instructions must be a string"}).encode(), "application/json", {}
    instructions = raw_instructions.strip() if isinstance(raw_instructions, str) and raw_instructions.strip() else None
    raw_language = payload.get("language")
    if raw_language is not None and not isinstance(raw_language, str):
        return 400, json.dumps({"error": "language must be a string"}).encode(), "application/json", {}
    language = raw_language.strip() if isinstance(raw_language, str) and raw_language.strip() else None

    try:
        speed = float(payload.get("speed", 1.0))
    except (ValueError, TypeError):
        return 400, json.dumps({"error": "speed must be a float"}).encode(), "application/json", {}

    try:
        model_spec = tts_models.resolve(model_key)
    except KeyError as exc:
        return 400, json.dumps({"error": str(exc)}).encode(), "application/json", {}

    if model_spec.mode == "dialogue":
        return (
            400,
            json.dumps(
                {
                    "error": (
                        f"model {model_spec.key!r} is a multi-speaker dialogue model; "
                        f"use POST {DIALOGUE_PATH} instead"
                    )
                }
            ).encode(),
            "application/json",
            {},
        )

    voice = tts.resolve_voice(payload.get("voice"), settings, model_spec)
    effective_device = "cuda" if model_spec.requires_backend_activation else settings.tts_device

    def _record(
        outcome: str,
        *,
        ran: bool,
        stats: dict[str, Any] | None = None,
        processing_s: float | None = None,
    ) -> None:
        audio_sec = (stats or {}).get("audio_seconds") if outcome == "ok" else None
        recent.record(
            kind="tts",
            outcome=outcome,
            started_at=started_at,
            model=model_spec.key,
            voice=bounded_voice(voice, model_spec.supported_voices),
            device=effective_device,
            audio_seconds=audio_sec,
            input_chars=len(text_str) if ran else None,
            processing_s=processing_s,
        )
        tracker.record_recent(
            model=model_spec.key,
            mode="single",
            outcome=outcome,
            duration_s=processing_s if processing_s is not None else max(0.0, time.time() - started_at),
            audio_seconds=audio_sec,
            input_chars=len(text_str) if ran else None,
            speaker_count=1,
            device=effective_device,
        )

    # --- GPU sidecar Tier 1 path (orpheus-3b, qwen3-tts-1.7b, chatterbox) ---
    if model_spec.requires_backend_activation:
        if response_format.lower().strip() not in ("mp3", "wav", "pcm", "opus", "aac", "flac"):
            return (
                400,
                json.dumps({"error": f"unsupported response_format: {response_format!r}"}).encode(),
                "application/json",
                {},
            )
        clip = tts_voices.resolve_voice_clip(settings, voice) if model_spec.supports_voice_cloning else None
        clip_path = clip.wav_path if clip is not None else None
        clip_transcript = clip.transcript if clip is not None else None
        effective_instructions = instructions if model_spec.supports_instructions else None

        request_id = tracker.start(model=model_spec.key, voice=voice, device="cuda", mode="single")
        metrics.tts_sessions_active.inc()

        if stream:
            def sidecar_stream_gen() -> Iterator[bytes]:
                stats: dict[str, Any] = {}
                synth_s = 0.0
                try:
                    t0 = time.monotonic()
                    chunks_iter = iter(
                        tts_sidecar.get_manager().synthesize_single_stream(
                            settings,
                            model_spec,
                            text=text_str,
                            voice=voice,
                            voice_clip_path=clip_path,
                            voice_clip_transcript=clip_transcript,
                            instructions=effective_instructions,
                            language=language,
                            speed=speed,
                        )
                    )
                    while True:
                        t_step = time.monotonic()
                        try:
                            pcm_chunk, sr = next(chunks_iter)
                        except StopIteration:
                            synth_s += time.monotonic() - t_step
                            break
                        synth_s += time.monotonic() - t_step
                        if pcm_chunk:
                            stats["audio_seconds"] = stats.get("audio_seconds", 0.0) + (
                                (len(pcm_chunk) // 2) / float(sr or model_spec.sample_rate)
                            )
                            encoded, _ = tts.pcm_to_format(
                                pcm_chunk, sr or model_spec.sample_rate, response_format
                            )
                            yield encoded
                    tracker.finish(request_id, ok=True)
                    metrics.tts_sessions_active.dec()
                    metrics.tts_requests_total.labels(outcome="ok").inc()
                    metrics.tts_chars_total.inc(len(text_str))
                    _record("ok", ran=True, stats=stats, processing_s=synth_s or (time.monotonic() - t0))
                except GeneratorExit:
                    tracker.finish(request_id, ok=False)
                    metrics.tts_sessions_active.dec()
                    _record("failed", ran=True, processing_s=synth_s)
                    raise
                except TTSSidecarVramBusy:
                    tracker.finish(request_id, ok=False)
                    tracker.record_rejected_vram()
                    metrics.tts_sessions_active.dec()
                    metrics.tts_requests_total.labels(outcome="rejected_vram").inc()
                    _record("rejected_vram", ran=False, processing_s=synth_s)
                    raise
                except Exception as exc:
                    tracker.finish(request_id, ok=False)
                    metrics.tts_sessions_active.dec()
                    metrics.tts_requests_total.labels(outcome="failed").inc()
                    _record("failed", ran=True, processing_s=synth_s)
                    logger.error("GPU TTS stream synthesis failed (%s): %s", model_spec.key, exc)
                    raise

            return 200, sidecar_stream_gen(), _content_type_for_format(response_format), {}

        synth_start = time.monotonic()
        stats: dict[str, Any] = {}
        try:
            pcm, sr = tts_sidecar.get_manager().synthesize_single(
                settings,
                model_spec,
                text=text_str,
                voice=voice,
                voice_clip_path=clip_path,
                voice_clip_transcript=clip_transcript,
                instructions=effective_instructions,
                language=language,
                speed=speed,
            )
            audio_sec = (len(pcm) // 2) / float(sr or model_spec.sample_rate)
            stats["audio_seconds"] = audio_sec
            audio_bytes, ct = tts.pcm_to_format(pcm, sr or model_spec.sample_rate, response_format)
            dur_ms = int(round(audio_sec * 1000.0))
            tracker.finish(request_id, ok=True)
            metrics.tts_sessions_active.dec()
            metrics.tts_requests_total.labels(outcome="ok").inc()
            metrics.tts_chars_total.inc(len(text_str))
            _record("ok", ran=True, stats=stats, processing_s=time.monotonic() - synth_start)
            return 200, audio_bytes, ct, {"X-Audio-Duration-Ms": str(dur_ms)}
        except TTSSidecarVramBusy as exc:
            tracker.finish(request_id, ok=False)
            tracker.record_rejected_vram()
            metrics.tts_sessions_active.dec()
            metrics.tts_requests_total.labels(outcome="rejected_vram").inc()
            _record("rejected_vram", ran=False, processing_s=time.monotonic() - synth_start)
            return _sidecar_error_response(exc)
        except TTSSidecarBadRequest as exc:
            tracker.finish(request_id, ok=False)
            metrics.tts_sessions_active.dec()
            metrics.tts_requests_total.labels(outcome="failed").inc()
            _record("failed", ran=True, processing_s=time.monotonic() - synth_start)
            return _sidecar_error_response(exc)
        except TTSSidecarError as exc:
            tracker.finish(request_id, ok=False)
            metrics.tts_sessions_active.dec()
            metrics.tts_requests_total.labels(outcome="failed").inc()
            _record("failed", ran=True, processing_s=time.monotonic() - synth_start)
            return _sidecar_error_response(exc)
        except TTSBadRequestError as exc:
            tracker.finish(request_id, ok=False)
            metrics.tts_sessions_active.dec()
            metrics.tts_requests_total.labels(outcome="failed").inc()
            _record("failed", ran=True, processing_s=time.monotonic() - synth_start)
            return 400, json.dumps({"error": str(exc)}).encode(), "application/json", {}
        except Exception as exc:
            tracker.finish(request_id, ok=False)
            metrics.tts_sessions_active.dec()
            metrics.tts_requests_total.labels(outcome="failed").inc()
            _record("failed", ran=True, processing_s=time.monotonic() - synth_start)
            logger.error("GPU TTS synthesis failed (%s): %s", model_spec.key, exc)
            return 500, json.dumps({"error": f"TTS synthesis failed: {exc}"}).encode(), "application/json", {}

    # --- Legacy Kokoro / Piper path (unchanged behavior) ---
    admission: vram.Admission | None = None
    if settings.tts_device == "cuda" and (model_spec.measured_peak_vram_mb or 0) > 0:
        warm = tts.get_tts_worker_manager().snapshot()
        already_warm = bool(warm) and warm.get("model") == model_spec.key and warm.get("device") == "cuda"
        admission = (
            None
            if already_warm
            else vram.admit(
                settings,
                model_key=model_spec.key,
                model_mb=model_spec.measured_peak_vram_mb,
                fallback_mb=settings.tts_vram_mb,
            )
        )
        if admission is not None and not admission.ok:
            tracker.record_rejected_vram()
            metrics.tts_requests_total.labels(outcome="rejected_vram").inc()
            _record("rejected_vram", ran=False)
            logger.warning(
                "TTS rejected: insufficient free VRAM (%s MiB free < %d MiB required)",
                admission.free_mb,
                admission.required_mb,
            )
            return (
                503,
                json.dumps(
                    {
                        "error": (
                            f"insufficient free VRAM for TTS ({admission.free_mb} MiB free, "
                            f"{admission.required_mb} MiB required)"
                        )
                    }
                ).encode(),
                "application/json",
                {"Retry-After": "15"},
            )

    request_id = tracker.start(model=model_spec.key, voice=voice, device=settings.tts_device, mode="single")
    metrics.tts_sessions_active.inc()

    if stream:
        def stream_generator() -> Iterator[bytes]:
            stats: dict[str, Any] = {}
            synth_s = 0.0
            try:
                chunks = iter(
                    tts.synthesize_stream(
                        text_str,
                        model=model_spec.key,
                        voice=voice,
                        response_format=response_format,
                        speed=speed,
                        settings=settings,
                        stats=stats,
                    )
                )
                while True:
                    t0 = time.monotonic()
                    try:
                        chunk = next(chunks)
                    except StopIteration:
                        synth_s += time.monotonic() - t0
                        break
                    synth_s += time.monotonic() - t0
                    yield chunk
                tracker.finish(request_id, ok=True)
                metrics.tts_sessions_active.dec()
                metrics.tts_requests_total.labels(outcome="ok").inc()
                metrics.tts_chars_total.inc(len(text_str))
                _record("ok", ran=True, stats=stats, processing_s=synth_s)
            except GeneratorExit:
                tracker.finish(request_id, ok=False)
                metrics.tts_sessions_active.dec()
                _record("failed", ran=True, processing_s=synth_s)
                raise
            except Exception as exc:
                tracker.finish(request_id, ok=False)
                metrics.tts_sessions_active.dec()
                metrics.tts_requests_total.labels(outcome="failed").inc()
                _record("failed", ran=True, processing_s=synth_s)
                logger.error("TTS stream synthesis failed: %s", exc)
                raise
            finally:
                if admission is not None:
                    admission.release()

        return 200, stream_generator(), _content_type_for_format(response_format), {}

    stats = {}
    synth_start = time.monotonic()
    recent_outcome = "failed"
    try:
        audio_bytes, ct = tts.synthesize(
            text_str,
            model=model_spec.key,
            voice=voice,
            response_format=response_format,
            speed=speed,
            settings=settings,
            stats=stats,
        )
        tracker.finish(request_id, ok=True)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="ok").inc()
        metrics.tts_chars_total.inc(len(text_str))
        recent_outcome = "ok"
        dur_ms = int(round(float(stats.get("audio_seconds", 0.0)) * 1000.0))
        return 200, audio_bytes, ct, {"X-Audio-Duration-Ms": str(dur_ms)}
    except TTSBadRequestError as exc:
        tracker.finish(request_id, ok=False)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="failed").inc()
        return 400, json.dumps({"error": str(exc)}).encode(), "application/json", {}
    except TTSUnavailableError as exc:
        tracker.finish(request_id, ok=False)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="failed").inc()
        return 503, json.dumps({"error": str(exc)}).encode(), "application/json", {}
    except Exception as exc:
        tracker.finish(request_id, ok=False)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="failed").inc()
        logger.error("TTS synthesis failed: %s", exc)
        return 500, json.dumps({"error": f"TTS synthesis failed: {exc}"}).encode(), "application/json", {}
    finally:
        if admission is not None:
            admission.release()
        _record(recent_outcome, ran=True, stats=stats, processing_s=time.monotonic() - synth_start)


def handle_dialogue_request(
    *,
    content_type: str,
    body: bytes,
    settings: Settings,
    tracker: TTSSessionTracker,
    draining: bool = False,
    recent: RecentRequests | None = None,
) -> tuple[int, bytes, str, dict[str, str]]:
    """Handle ``POST /v1/audio/speech/dialogue`` (LS-21 / IN-96).

    Request JSON:
      {
        "model": "moss-ttsd-8b | vibevoice-7b | dia-1.6b",
        "speakers": [{"id": "A", "voice": "..."}, ...],
        "turns": [{"speaker": "A", "text": "..."}, ...],
        "instructions": "optional natural-language pacing/style direction",
        "response_format": "mp3 | wav | pcm"
      }
    """
    recent = recent or get_recent_requests()
    started_at = time.time()
    if draining:
        recent.record(kind="tts", outcome="draining", started_at=started_at)
        return 503, json.dumps({"error": "server is draining"}).encode(), "application/json", {"Retry-After": "15"}

    try:
        payload = _parse_request_payload(content_type, body)
    except TTSBadRequestError as exc:
        return 400, json.dumps({"error": str(exc)}).encode(), "application/json", {}

    model_key = payload.get("model")
    if not model_key or not isinstance(model_key, str):
        return 400, json.dumps({"error": "missing required field 'model'"}).encode(), "application/json", {}
    try:
        model_spec = tts_models.resolve(model_key)
    except KeyError as exc:
        return 400, json.dumps({"error": str(exc)}).encode(), "application/json", {}

    if model_spec.mode not in ("dialogue", "both"):
        return (
            400,
            json.dumps(
                {
                    "error": (
                        f"model {model_spec.key!r} is single-turn only (mode={model_spec.mode!r}); "
                        f"use POST {SPEECH_PATH} instead"
                    )
                }
            ).encode(),
            "application/json",
            {},
        )

    response_format = str(payload.get("response_format", "mp3") or "mp3").lower().strip()
    if response_format not in _DIALOGUE_FORMATS:
        return (
            400,
            json.dumps(
                {
                    "error": (
                        f"unsupported response_format {response_format!r} for dialogue; "
                        f"expected one of {sorted(_DIALOGUE_FORMATS)}"
                    )
                }
            ).encode(),
            "application/json",
            {},
        )

    raw_speakers = payload.get("speakers")
    if not isinstance(raw_speakers, list) or not raw_speakers:
        return (
            400,
            json.dumps({"error": "missing or empty required field 'speakers' (non-empty array)"}).encode(),
            "application/json",
            {},
        )
    if len(raw_speakers) > model_spec.max_speakers:
        return (
            400,
            json.dumps(
                {
                    "error": (
                        f"model {model_spec.key!r} supports at most {model_spec.max_speakers} speaker(s), "
                        f"got {len(raw_speakers)}"
                    )
                }
            ).encode(),
            "application/json",
            {},
        )

    seen_ids: set[str] = set()
    resolved_speakers: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_speakers):
        if not isinstance(item, dict):
            return 400, json.dumps({"error": f"speakers[{idx}] must be an object"}).encode(), "application/json", {}
        spk_id = str(item.get("id", "")).strip()
        voice = str(item.get("voice", "")).strip() or model_spec.default_voice
        if not spk_id:
            return 400, json.dumps({"error": f"speakers[{idx}].id must be a non-empty string"}).encode(), "application/json", {}
        if spk_id in seen_ids:
            return 400, json.dumps({"error": f"duplicate speaker id {spk_id!r}"}).encode(), "application/json", {}
        seen_ids.add(spk_id)
        clip = tts_voices.resolve_voice_clip(settings, voice)
        resolved_speakers.append(
            {
                "id": spk_id,
                "voice": voice,
                "voice_clip_path": clip.wav_path if clip is not None else None,
                "voice_clip_transcript": clip.transcript if clip is not None else None,
            }
        )

    raw_turns = payload.get("turns")
    if not isinstance(raw_turns, list) or not raw_turns:
        return (
            400,
            json.dumps({"error": "missing or empty required field 'turns' (non-empty array)"}).encode(),
            "application/json",
            {},
        )

    cleaned_turns: list[dict[str, str]] = []
    total_chars = 0
    for idx, turn in enumerate(raw_turns):
        if not isinstance(turn, dict):
            return 400, json.dumps({"error": f"turns[{idx}] must be an object"}).encode(), "application/json", {}
        spk_id = str(turn.get("speaker", "")).strip()
        txt = str(turn.get("text", "")).strip()
        if spk_id not in seen_ids:
            return (
                400,
                json.dumps({"error": f"turns[{idx}].speaker {spk_id!r} is not declared in 'speakers'"}).encode(),
                "application/json",
                {},
            )
        if not txt:
            return 400, json.dumps({"error": f"turns[{idx}].text must not be empty"}).encode(), "application/json", {}
        total_chars += len(txt)
        cleaned_turns.append({"speaker": spk_id, "text": txt})

    max_chars = int(getattr(settings, "tts_dialogue_max_chars", 20000))
    if total_chars > max_chars:
        return (
            400,
            json.dumps(
                {"error": f"dialogue total characters ({total_chars}) exceeds limit ({max_chars})"}
            ).encode(),
            "application/json",
            {},
        )

    raw_instructions = payload.get("instructions")
    instructions = (
        str(raw_instructions).strip()
        if isinstance(raw_instructions, str) and raw_instructions.strip()
        else None
    )
    effective_instructions = instructions if model_spec.supports_instructions else None

    def _record(
        outcome: str,
        *,
        ran: bool,
        audio_sec: float | None = None,
        processing_s: float | None = None,
    ) -> None:
        recent.record(
            kind="tts",
            outcome=outcome,
            started_at=started_at,
            model=model_spec.key,
            voice="other",
            device="cuda",
            audio_seconds=audio_sec if outcome == "ok" else None,
            input_chars=total_chars if ran else None,
            processing_s=processing_s,
        )
        tracker.record_recent(
            model=model_spec.key,
            mode="dialogue",
            outcome=outcome,
            duration_s=processing_s if processing_s is not None else max(0.0, time.time() - started_at),
            audio_seconds=audio_sec if outcome == "ok" else None,
            input_chars=total_chars if ran else None,
            speaker_count=len(resolved_speakers),
            device="cuda",
        )

    request_id = tracker.start(
        model=model_spec.key,
        voice=f"{len(resolved_speakers)}spk",
        device="cuda",
        mode="dialogue",
    )
    metrics.tts_sessions_active.inc()
    synth_start = time.monotonic()

    try:
        pcm, sr = tts_sidecar.get_manager().synthesize_dialogue(
            settings,
            model_spec,
            speakers=resolved_speakers,
            turns=cleaned_turns,
            instructions=effective_instructions,
        )
        audio_sec = (len(pcm) // 2) / float(sr or model_spec.sample_rate)
        audio_bytes, ct = tts.pcm_to_format(pcm, sr or model_spec.sample_rate, response_format)
        dur_ms = int(round(audio_sec * 1000.0))
        tracker.finish(request_id, ok=True)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="ok").inc()
        metrics.tts_chars_total.inc(total_chars)
        _record("ok", ran=True, audio_sec=audio_sec, processing_s=time.monotonic() - synth_start)
        return 200, audio_bytes, ct, {"X-Audio-Duration-Ms": str(dur_ms)}
    except TTSSidecarVramBusy as exc:
        tracker.finish(request_id, ok=False)
        tracker.record_rejected_vram()
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="rejected_vram").inc()
        _record("rejected_vram", ran=False, processing_s=time.monotonic() - synth_start)
        return _sidecar_error_response(exc)
    except TTSSidecarError as exc:
        tracker.finish(request_id, ok=False)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="failed").inc()
        _record("failed", ran=True, processing_s=time.monotonic() - synth_start)
        return _sidecar_error_response(exc)
    except TTSBadRequestError as exc:
        tracker.finish(request_id, ok=False)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="failed").inc()
        _record("failed", ran=True, processing_s=time.monotonic() - synth_start)
        return 400, json.dumps({"error": str(exc)}).encode(), "application/json", {}
    except Exception as exc:
        tracker.finish(request_id, ok=False)
        metrics.tts_sessions_active.dec()
        metrics.tts_requests_total.labels(outcome="failed").inc()
        _record("failed", ran=True, processing_s=time.monotonic() - synth_start)
        logger.error("Dialogue TTS synthesis failed (%s): %s", model_spec.key, exc)
        return 500, json.dumps({"error": f"Dialogue TTS synthesis failed: {exc}"}).encode(), "application/json", {}
