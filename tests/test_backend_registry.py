from __future__ import annotations

import pytest

from live_stt.backends.registry import BACKENDS, ENGINE_ALIASES, available_flavors, canonical_engine, resolve


def test_resolve_known_pair_returns_the_real_pinned_spec() -> None:
    spec = resolve("parakeet", "cpu")
    assert spec.source == "github_release"
    assert spec.repo == "mudler/parakeet.cpp"
    assert spec.tag == "v0.5.0"
    assert len(spec.sha256) == 64


def test_resolve_unknown_pair_raises_key_error() -> None:
    with pytest.raises(KeyError, match="no registered backend"):
        resolve("parakeet", "vulkan")


def test_parakeet_cuda_is_registered_and_self_contained_source() -> None:
    spec = resolve("parakeet", "cuda")
    assert spec.source == "github_release"
    assert spec.tag == "v0.5.0"
    assert len(spec.sha256) == 64
    assert spec.sha256 != resolve("parakeet", "cpu").sha256


def test_whisper_cpu_is_a_github_release_with_headers_fetched_separately() -> None:
    spec = resolve("whisper", "cpu")
    assert spec.source == "github_release"
    assert spec.repo == "ggerganov/whisper.cpp"
    assert "whisper.h" in spec.header_urls
    assert "ggml.h" in spec.header_urls


def test_cuda_backends_are_cuda12_builds_so_pascal_gpus_work() -> None:
    # CUDA 13 dropped Pascal (sm_6x): the old cuda/ghcr "main-cuda" artifacts were
    # CUDA 13 and crashed with "no kernel image is available" on a Quadro P1000.
    # Both CUDA entries must stay CUDA 12 builds. (Architectures themselves were
    # checked with cuobjdump against the real artifacts, not assertable here.)
    parakeet = resolve("parakeet", "cuda")
    assert "cuda12" in parakeet.asset_filename
    whisper = resolve("whisper", "cuda")
    assert whisper.source == "github_release"  # our own build; upstream has no CUDA 12 artifact
    assert "cuda12" in whisper.asset_filename
    assert len(whisper.sha256) == 64
    assert whisper.pinned_version == whisper.tag


def test_available_flavors_for_parakeet() -> None:
    assert available_flavors("parakeet") == ["cpu", "cuda"]


def test_available_flavors_for_unknown_engine_is_empty() -> None:
    assert available_flavors("does-not-exist") == []


def test_all_registered_backends_are_wired() -> None:
    # As of LS-5 Phase 7d, every registered entry is actually consumed by
    # worker/CMakeLists.txt + live_stt/session.py's runtime dispatch -- the
    # `wired` field is kept as an explicit place to land a future
    # registered-but-not-yet-consumed entry, not because one exists today.
    assert all(spec.wired for spec in BACKENDS.values())


def test_parakeet_tdt_aliases_to_parakeet_not_a_separate_registry_entry() -> None:
    # parakeet_tdt (live_stt_worker_parakeet_tdt) links the exact same
    # `parakeet` CMake target as the streaming engine -- see
    # worker/CMakeLists.txt -- so it deliberately reuses "parakeet"'s
    # registry entry rather than duplicating it.
    assert ENGINE_ALIASES["parakeet_tdt"] == "parakeet"
    assert canonical_engine("parakeet_tdt") == "parakeet"
    assert resolve("parakeet_tdt", "cpu") == resolve("parakeet", "cpu")
    assert ("parakeet_tdt", "cpu") not in BACKENDS


def test_canonical_engine_is_a_noop_for_non_aliased_engines() -> None:
    assert canonical_engine("parakeet") == "parakeet"
    assert canonical_engine("whisper") == "whisper"


def test_nemo_speech_cuda_backend_entry() -> None:
    spec = resolve("nemo_speech", "cuda")
    assert spec.source == "github_release"
    assert spec.repo == "NVIDIA/NeMo-Speech.cpp" and spec.tag == "v0.3.0"
    assert spec.asset_filename == "nemo-speech-0.3.0-linux-x86_64-cuda.tar.gz"
    assert spec.sha256 == "eca00a1f67d3ca200ddba11dd71c4f3d67e044cc0939d17d073978e40b995917"
    assert available_flavors("nemo_speech") == ["cpu", "cuda"]


def test_nemo_speech_cpu_backend_entry() -> None:
    spec = resolve("nemo_speech", "cpu")
    assert spec.source == "github_release"
    assert spec.repo == "NVIDIA/NeMo-Speech.cpp" and spec.tag == "v0.3.0"
    assert spec.asset_filename == "nemo-speech-0.3.0-linux-x86_64-cpu.tar.gz"
    assert spec.sha256 == "255f12b722ab15b2a38a51cf125d56e3fa97058b528f7e895b39d6a473deb06e"
    assert spec.lib_filename == "bin/nemo-speech"
    assert spec.wired is True


def test_gpu_tts_backends_are_registered_as_opt_in_python_venvs() -> None:
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    expected = {
        "orpheus": (10000, 8.0, "requirements-tts-orpheus.txt"),
        "qwen3_tts": (8000, 8.0, "requirements-tts-qwen3.txt"),
        "chatterbox": (8000, 8.0, "requirements-tts-chatterbox.txt"),
        "dia": (8000, 8.0, "requirements-tts-dia.txt"),
        "moss_ttsd": (22000, 8.0, "requirements-tts-moss-ttsd.txt"),
        "vibevoice": (20000, 8.0, "requirements-tts-vibevoice.txt"),
    }
    for engine, (min_vram, min_cc, req_file) in expected.items():
        spec = resolve(engine, "cuda")
        assert spec.source == "python_venv"
        assert spec.category == "tts"
        assert spec.auto_upgrade is False
        assert spec.wired is True
        assert spec.min_vram_mb == min_vram
        assert spec.min_compute_cap == min_cc
        assert spec.lib_filename == "venv/bin/python"
        assert spec.requirements_file == req_file
        if (repo_root / "requirements-tts-kokoro.txt").is_file():
            assert (repo_root / req_file).is_file(), f"missing {req_file}"
        assert available_flavors(engine) == ["cuda"]


def test_chatterbox_requirements_avoid_py312_numpy_backtrack() -> None:
    """Regression: chatterbox-tts<=0.1.6 pins numpy<1.26.0 (no Python 3.12 wheel;
    sdist build fails with BackendUnavailable: Cannot import 'setuptools.build_meta').
    Unpinned torch>=2.5.0 caused pip to pick newer torch first and backtrack into
    chatterbox-tts 0.1.6 before backtracking torch."""
    from pathlib import Path

    req_file = Path(__file__).resolve().parent.parent / "requirements-tts-chatterbox.txt"
    if not req_file.is_file():
        pytest.skip("requirements-tts-chatterbox.txt not shipped in test-unit image")
    lines = [
        line.strip()
        for line in req_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert any(line.startswith("chatterbox-tts>=0.1.7") or line.startswith("chatterbox-tts==0.1.7") for line in lines)
    assert any(line.startswith("torch==2.6.0") for line in lines)
    assert any(line.startswith("torchaudio==2.6.0") for line in lines)
