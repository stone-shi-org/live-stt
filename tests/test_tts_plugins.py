"""Offline unit tests for ``live_stt/tts_plugins/`` pure helpers.

Zero PyTorch / transformers / GPU dependencies -- imports only the stdlib-safe
helper functions and plugin classes (without calling ``load()``) to verify
token decoding, script formatting, turn chunking, crossfading, model-path
resolution, and LS-21 invariants (e.g. VibeVoice 1.5B refusal).
"""

from __future__ import annotations

import array
from pathlib import Path

import pytest

from live_stt.tts_plugins import base, dia, moss_ttsd, orpheus, qwen3_tts, vibevoice


def test_chunk_sentences_respects_bounds_and_preserves_text() -> None:
    text = "Hello world! How are you doing today? This is a longer sentence that should be kept intact."
    chunks = base.chunk_sentences(text, max_chars=45)
    assert len(chunks) >= 2
    assert all(len(c) <= 45 or " " not in c for c in chunks)
    joined = " ".join(chunks)
    for word in ("Hello", "world!", "today?", "intact."):
        assert word in joined


def test_merge_consecutive_turns_combines_adjacent_same_speaker() -> None:
    turns = [
        {"speaker": "A", "text": "Hello."},
        {"speaker": "A", "text": "Nice to see you."},
        {"speaker": "B", "text": "You too!"},
        {"speaker": "A", "text": "Let's dive in."},
    ]
    merged = base.merge_consecutive_turns(turns)
    assert merged == [
        {"speaker": "A", "text": "Hello. Nice to see you."},
        {"speaker": "B", "text": "You too!"},
        {"speaker": "A", "text": "Let's dive in."},
    ]


def test_partition_dialogue_turns_splits_at_word_budget() -> None:
    turns = [
        {"speaker": "A", "text": " ".join(["word"] * 120)},
        {"speaker": "B", "text": " ".join(["reply"] * 120)},
        {"speaker": "A", "text": " ".join(["more"] * 120)},
    ]
    chunks = base.partition_dialogue_turns(turns, max_words=200)
    assert len(chunks) == 3
    assert sum(len(c) for c in chunks) == 3

    big_chunks = base.partition_dialogue_turns(turns, max_words=300)
    assert len(big_chunks) == 2
    assert len(big_chunks[0]) == 2
    assert len(big_chunks[1]) == 1


def test_float_to_int16_pcm_clips_and_encodes() -> None:
    # Unit-range input maps directly onto int16 [-32767, 32767]
    pcm_unit = base.float_to_int16_pcm([-1.0, 0.0, 0.5, 1.0])
    arr_unit = array.array("h")
    arr_unit.frombytes(pcm_unit)
    assert list(arr_unit) == [-32767, 0, 16383, 32767]

    # Over-unity input peak-normalizes cleanly instead of hard clipping
    pcm_hot = base.float_to_int16_pcm([-2.0, -1.0, 0.0, 1.0, 2.0])
    arr_hot = array.array("h")
    arr_hot.frombytes(pcm_hot)
    assert list(arr_hot) == [-32767, -16383, 0, 16383, 32767]


def test_crossfade_pcm_int16_blends_segments_smoothly() -> None:
    sr = 1000
    a = array.array("h", [10000] * 100).tobytes()
    b = array.array("h", [-10000] * 100).tobytes()
    out = base.crossfade_pcm_int16([a, b], sample_rate=sr, fade_ms=20.0)
    arr = array.array("h")
    arr.frombytes(out)
    # 100 + 100 - 20 overlap samples = 180 samples
    assert len(arr) == 180
    # Beginning matches a, end matches b, middle crosses near 0
    assert arr[0] == 10000
    assert arr[-1] == -10000
    assert abs(arr[90]) < 2000


def test_resolve_local_model_source_prefers_local_directory(tmp_path: Path) -> None:
    repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    # Absent locally -> returns (hf_repo_id, False)
    assert base.resolve_local_model_source(str(tmp_path), "qwen3-tts-1.7b", repo_id) == (repo_id, False)

    # Present under <models_dir>/tts/<model_key> -> returns (local_dir, True)
    local_dir = tmp_path / "tts" / "qwen3-tts-1.7b"
    local_dir.mkdir(parents=True)
    (local_dir / "config.json").write_text("{}")
    assert base.resolve_local_model_source(str(tmp_path), "qwen3-tts-1.7b", repo_id) == (str(local_dir), True)


def test_orpheus_extract_snac_layers_decodes_seven_token_frames() -> None:
    # Build two valid 7-token SNAC frames using Canopy Labs' exact k*4096 offsets
    start = orpheus.CODE_OFFSET  # 128266
    frame0 = [start + k * 4096 + (10 + k) for k in range(7)]
    frame1 = [start + k * 4096 + (100 + k) for k in range(7)]
    # Wrap with start-of-audio / end-of-speech + incomplete 3-token tail
    token_ids = [
        orpheus.SOA_TOKEN_ID,
        *frame0,
        *frame1,
        start + 1,
        start + 4096 + 2,
        start + 8192 + 3,
        orpheus.EOS_TOKEN_ID,
    ]
    l0, l1, l2 = orpheus.extract_orpheus_snac_layers(token_ids)
    # Frame 0: l0=[10], l1=[11, 14], l2=[12, 13, 15, 16]
    # Frame 1: l0=[100], l1=[101, 104], l2=[102, 103, 105, 106]
    assert l0 == [10, 100]
    assert l1 == [11, 14, 101, 104]
    assert l2 == [12, 13, 15, 16, 102, 103, 105, 106]


def test_qwen3_language_normalization() -> None:
    assert qwen3_tts.normalize_qwen_language(None) == "Auto"
    assert qwen3_tts.normalize_qwen_language("en") == "English"
    assert qwen3_tts.normalize_qwen_language("en-US") == "English"
    assert qwen3_tts.normalize_qwen_language("zh-CN") == "Chinese"
    assert qwen3_tts.normalize_qwen_language("ja") == "Japanese"
    assert qwen3_tts.normalize_qwen_language("French") == "French"


def test_dia_format_script_maps_two_speakers_and_rejects_three() -> None:
    speakers = [{"id": "host"}, {"id": "guest"}]
    turns = [
        {"speaker": "host", "text": "Welcome back! (laughs)"},
        {"speaker": "guest", "text": "Glad to be here."},
    ]
    script = dia.format_dia_script(speakers, turns)
    assert script == "[S1] Welcome back! (laughs) [S2] Glad to be here."

    with pytest.raises(ValueError, match="1 or 2 speakers"):
        dia.format_dia_script([{"id": "A"}, {"id": "B"}, {"id": "C"}], turns)


def test_moss_format_script_maps_up_to_five_speakers() -> None:
    speakers = [{"id": "A"}, {"id": "B"}, {"id": "C"}]
    turns = [
        {"speaker": "A", "text": "First."},
        {"speaker": "B", "text": "Second."},
        {"speaker": "C", "text": "Third."},
    ]
    script = moss_ttsd.format_moss_script(speakers, turns)
    assert script == "[S1] First.\n[S2] Second.\n[S3] Third."

    with pytest.raises(ValueError, match="1 to 5 speakers"):
        moss_ttsd.format_moss_script([{"id": str(i)} for i in range(6)], [])


def test_vibevoice_format_script_and_1_5b_refusal() -> None:
    speakers = [{"id": "Alice"}, {"id": "Bob"}]
    turns = [
        {"speaker": "Alice", "text": "Let's talk podcasts."},
        {"speaker": "Bob", "text": "Sounds great!"},
    ]
    script = vibevoice.format_vibevoice_script(speakers, turns)
    assert script == "Speaker 1: Let's talk podcasts.\nSpeaker 2: Sounds great!"

    with pytest.raises(ValueError, match="1 to 4 speakers"):
        vibevoice.format_vibevoice_script([{"id": str(i)} for i in range(5)], [])

    # LS-21 invariant: VibeVoice 1.5B must be refused even if overridden via config.
    plugin = vibevoice.VibeVoicePlugin()
    with pytest.raises(RuntimeError, match="1.5B is explicitly disallowed"):
        plugin.load(
            model_key="vibevoice-7b",
            hf_repo_id="microsoft/VibeVoice-1.5B",
            secondary_hf_repo_id=None,
            models_dir="/nonexistent",
            device="cuda",
            options={},
        )

    plugin2 = vibevoice.VibeVoicePlugin()
    with pytest.raises(RuntimeError, match="1.5B is explicitly disallowed"):
        plugin2.load(
            model_key="vibevoice-7b",
            hf_repo_id="vibevoice/VibeVoice-7B-hf",
            secondary_hf_repo_id=None,
            models_dir="/nonexistent",
            device="cuda",
            options={"repo_override": "some-org/VibeVoice-1.5B-Q8"},
        )


def test_moss_ttsd_load_omits_local_files_only_from_auto_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: MossTTSDelayProcessor.from_pretrained() forwards extra kwargs
    to ProcessorMixin.__init__(), which raises TypeError on `local_files_only`."""
    import sys
    import types

    captured_proc_kwargs: dict[str, object] = {}

    class _FakeAudioTok:
        def to(self, device: str):
            return self

    class _FakeProcessor:
        audio_tokenizer = _FakeAudioTok()
        model_config = types.SimpleNamespace(sampling_rate=24000)

        @classmethod
        def from_pretrained(cls, src: str, **kwargs):
            captured_proc_kwargs.update(kwargs)
            if "local_files_only" in kwargs:
                raise TypeError("Unexpected keyword argument local_files_only.")
            return cls()

    class _FakeModel:
        def eval(self):
            return self

        @classmethod
        def from_pretrained(cls, src: str, **kwargs):
            return cls()

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = _FakeProcessor  # type: ignore[attr-defined]
    fake_transformers.AutoModel = _FakeModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    plugin = moss_ttsd.MossTTSDPlugin()
    plugin.load(
        model_key="moss-ttsd-8b",
        hf_repo_id="OpenMOSS-Team/MOSS-TTSD-v1.0",
        secondary_hf_repo_id="OpenMOSS-Team/MOSS-Audio-Tokenizer",
        models_dir="/nonexistent",
        device="cpu",
        options={},
    )
    assert "local_files_only" not in captured_proc_kwargs
    assert captured_proc_kwargs.get("trust_remote_code") is True


def test_chatterbox_patches_missing_perth_watermarker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: setuptools>=82 removed pkg_resources, causing resemble-perth to
    leave PerthImplicitWatermarker=None and Chatterbox.__init__ to crash with
    TypeError: 'NoneType' object is not callable."""
    import sys
    import types

    from live_stt.tts_plugins import chatterbox

    class _DummyWM:
        pass

    fake_perth = types.ModuleType("perth")
    fake_perth.PerthImplicitWatermarker = None  # type: ignore[attr-defined]
    fake_perth.DummyWatermarker = _DummyWM  # type: ignore[attr-defined]

    class _FakeMTL:
        sr = 24000

        @classmethod
        def from_pretrained(cls, device: str):
            # Emulates chatterbox.mtl_tts calling perth.PerthImplicitWatermarker()
            assert fake_perth.PerthImplicitWatermarker is _DummyWM
            fake_perth.PerthImplicitWatermarker()
            return cls()

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_cb = types.ModuleType("chatterbox")
    fake_cb_mtl = types.ModuleType("chatterbox.mtl_tts")
    fake_cb_mtl.ChatterboxMultilingualTTS = _FakeMTL  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "perth", fake_perth)
    monkeypatch.setitem(sys.modules, "chatterbox", fake_cb)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", fake_cb_mtl)

    plugin = chatterbox.ChatterboxPlugin()
    plugin.load(
        model_key="chatterbox",
        hf_repo_id="ResembleAI/chatterbox",
        secondary_hf_repo_id=None,
        models_dir="/nonexistent",
        device="cpu",
        options={},
    )
    assert plugin.sample_rate == 24000


def test_vibevoice_load_does_not_force_sdpa_and_builds_chat_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: VibeVoiceAcousticTokenizerModel rejects attn_implementation='sdpa'
    and VibeVoiceProcessor expects apply_chat_template(conversation, ...)."""
    import sys
    import types

    captured_model_kwargs: dict[str, object] = {}

    class _FakeProc:
        feature_extractor = types.SimpleNamespace(sampling_rate=24000)

        @classmethod
        def from_pretrained(cls, src: str, **kwargs):
            return cls()

    class _FakeModel:
        def eval(self):
            return self

        @classmethod
        def from_pretrained(cls, src: str, **kwargs):
            captured_model_kwargs.update(kwargs)
            return cls()

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = _FakeProc  # type: ignore[attr-defined]
    fake_transformers.AutoModelForTextToWaveform = _FakeModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    plugin = vibevoice.VibeVoicePlugin()
    plugin.load(
        model_key="vibevoice-7b",
        hf_repo_id="vibevoice/VibeVoice-7B-hf",
        secondary_hf_repo_id=None,
        models_dir="/nonexistent",
        device="cpu",
        options={},
    )
    assert "attn_implementation" not in captured_model_kwargs

    conv = plugin._build_conversation(
        [
            {"id": "host_a", "voice_clip_path": "/tmp/a.wav"},
            {"id": "host_b"},
        ],
        [
            {"speaker": "host_a", "text": "Hello"},
            {"speaker": "host_b", "text": "Hi"},
            {"speaker": "host_a", "text": "Again"},
        ],
    )
    assert conv == [
        {"role": "0", "content": [{"type": "text", "text": "Hello"}, {"type": "audio", "path": "/tmp/a.wav"}]},
        {"role": "1", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "0", "content": [{"type": "text", "text": "Again"}]},
    ]
