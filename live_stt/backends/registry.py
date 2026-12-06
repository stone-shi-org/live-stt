"""Backend artifact registry (LS-5 Phase 7b/7d): which upstream prebuilt
artifact to download for each (engine, flavor) pair, replacing "vendor +
build from source" with "download and verify" -- one layer down from
live_stt/models.py's registry (model WEIGHTS) for the engine
BINARY/LIBRARY itself.

Two real, verified sources, not invented (see the LS-5 Jira ticket for the
full nm -D/ldd/docker-extraction investigation):

- "github_release": a real GitHub release asset, downloaded and
  sha256-verified whole (scripts/fetch_backend.sh mirrors this in bash for
  the early Docker build layer -- see that script's docstring for why it's
  a second implementation, not a shared one). Used for parakeet:cpu,
  parakeet:cuda, and whisper:cpu.
- "oci_image": specific files extracted from a real, digest-pinned OCI
  container image (`docker create` + `docker cp`, see
  live_stt/backends/installer.py's _install_oci_image), each individually
  sha256-verified. Used for whisper:cuda ONLY -- ggerganov/whisper.cpp
  publishes no Linux+CUDA GitHub release at all (confirmed by scanning
  every release back through 2025: only Windows cublas builds exist), but
  DOES publish `ghcr.io/ggml-org/whisper.cpp:main-cuda` for linux/amd64.
  Pinned by the image's own immutable manifest-index digest (NOT the
  floating "main-cuda" tag) -- resolved for real via the real
  ghcr.io token+manifest HTTP endpoints, not assumed. Requires a reachable
  `docker` (e.g. a mounted host socket) wherever the installer runs -- a
  real, documented limitation this source type has that "github_release"
  does not; see installer.py.

Real, load-bearing facts specific to each entry, confirmed by actually
building and linking (not assumed from either project's docs):

- parakeet's release .so's (both flavors) link ggml STATICALLY into
  themselves -- `ldd` on the cpu flavor shows nothing but
  libgomp/libstdc++/libm/libgcc_s/libc; the cuda flavor additionally
  bundles its OWN libcudart/libcublas/libcublasLt right in the tarball,
  needing only the real driver's libcuda.so.1 (injected by
  nvidia-container-toolkit's `--gpus all`) at actual runtime. `nm -D` on
  both shows pk::set_num_threads/shutdown_backend/num_threads exported as
  public dynamic symbols even though the private header that originally
  declared them (parakeet.cpp's src/ggml_graph.hpp) isn't shipped in
  either package -- see worker/pk_private.hpp, which declares them
  ourselves.
- whisper's release "bin" tarball (cpu) ships NO plain libggml-cpu.so at
  all -- only per-microarchitecture variants (libggml-cpu-x64.so,
  -icelake.so, -sapphirerapids.so, ...), loaded at RUNTIME via ggml's own
  `ggml_backend_load_all()` directory-scan/dlopen mechanism. This is NOT
  automatic inside whisper_init() -- every upstream example (cli.cpp,
  server.cpp, ...) calls it as literally the first line of main(), and our
  own worker/main_whisper.cpp now does too (LSTT_WHISPER_PREBUILT only --
  see that file's comment). Headers (whisper.h + the ggml/include/*.h it
  transitively pulls in) are not in the tarball at all and are fetched
  separately as raw source text at the SAME release tag.
- whisper:cuda's oci_image DOES ship a single already-selected
  libggml-cpu.so/libggml-cuda.so (that image was built for one specific
  target, not distributed as multiple variants) -- and its libggml-cuda.so
  calls the CUDA Driver API's newer VMM-based memory-pool functions
  directly (cuMemCreate, cuMemMap, ... -- confirmed via
  `nm -D --undefined-only`), needing worker/cuda_driver_stub.c's
  build-time-only link stub the same way the from-source CUDA build needs
  CUDA::cuda_driver, but without requiring the CUDA toolkit to get it.
  Headers are fetched from the whisper:cpu entry's SAME tag (b5130) as a
  reasonable, but not byte-for-byte git-commit-confirmed, match -- the
  ghcr.io "main-cuda" image's own libwhisper.so.1.9.4 SONAME and the real
  "v1.9.4" GitHub tag were published the same day as b5130, but no exact
  commit-identity check was possible from the image's metadata alone; flag
  this for the real-GPU verification pass (a genuine header/binary ABI
  mismatch would very likely surface loudly -- a crash or obviously wrong
  struct field -- not silently).

No cpu/gpu split baked into the Docker image anymore as of this phase
(LS-5's explicit goal) -- every flavor here is fetched, either at image
build time (the *_cpu entries, baked in as the image's initial default) or
at runtime via the admin UI/API (any flavor, including switching an
engine to cuda without rebuilding the image) -- see
live_stt/session.py's per-engine active-backend dispatch and
live_stt/backends/installer.py's flavor-consistency check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ggerganov/whisper.cpp's ggml/include/*.h + include/whisper.h, fetched as
# raw source text (never built) at the SAME tag as the whisper:cpu release
# artifact below -- whisper.h #includes ggml.h/ggml-cpu.h, which itself
# #includes ggml-backend.h and others, so the full set is fetched rather
# than chasing one #include error at a time (confirmed necessary by
# actually compiling against a partial set first and hitting exactly that).
_WHISPER_HEADER_TAG = "b5130"
_WHISPER_HEADER_BASE = f"https://raw.githubusercontent.com/ggerganov/whisper.cpp/{_WHISPER_HEADER_TAG}"
_WHISPER_GGML_HEADERS = (
    "ggml-alloc.h", "ggml-backend.h", "ggml-blas.h", "ggml-cann.h", "ggml-cpp.h",
    "ggml-cpu.h", "ggml-cuda.h", "ggml-et.h", "ggml-hexagon.h", "ggml-metal.h",
    "ggml-opencl.h", "ggml-openvino.h", "ggml-opt.h", "ggml-rpc.h", "ggml-sycl.h",
    "ggml-virtgpu.h", "ggml-vulkan.h", "ggml-webgpu.h", "ggml-zdnn.h", "ggml-zendnn.h",
    "ggml.h", "gguf.h",
)
_WHISPER_HEADER_URLS: dict[str, str] = {
    name: f"{_WHISPER_HEADER_BASE}/ggml/include/{name}" for name in _WHISPER_GGML_HEADERS
}
_WHISPER_HEADER_URLS["whisper.h"] = f"{_WHISPER_HEADER_BASE}/include/whisper.h"


@dataclass(frozen=True, slots=True)
class BackendSpec:
    engine: str  # "parakeet" | "whisper" | "nemo_speech" | GPU TTS engines
    flavor: str  # "cpu" | "cuda"
    source: str  # "github_release" | "oci_image" | "python_venv"

    # --- source == "github_release" ---
    repo: str = ""  # "owner/name" on github.com
    tag: str = ""  # exact release tag, pinned -- NEVER "latest"
    asset_filename: str = ""
    sha256: str = ""  # of the whole downloaded tarball

    # --- source == "oci_image" ---
    image_repo: str = ""  # e.g. "ggml-org/whisper.cpp"
    image_registry: str = "ghcr.io"
    image_digest: str = ""  # pinned "sha256:..." manifest-index digest -- NEVER a floating tag
    # dest filename -> (absolute path inside the image, expected sha256)
    image_files: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Shared-lib SONAME symlink chain the installer must create after
    # extraction (dest symlink name -> its target filename, both within
    # the same install directory). github_release tarballs already embed
    # the correct chain (tar preserves symlinks natively); oci_image
    # extraction is individual file copies and needs this explicitly --
    # confirmed necessary by actually linking against a directory missing
    # these (ld/the dynamic loader look for the exact SONAME-versioned
    # name, e.g. "libwhisper.so.1", not just the fully-versioned real file).
    symlinks: dict[str, str] = field(default_factory=dict)

    # --- source == "python_venv" (LS-21 GPU TTS sidecar engines) ---
    # Repo-root-relative pinned requirements file (shipped in Dockerfile runtime
    # stage, installed into an isolated venv under <backends_dir>/<engine>/...).
    requirements_file: str = ""

    # Headers not shipped in the artifact itself (whisper's "bin" release
    # AND its oci_image both lack them) -- fetched separately as raw
    # source text. dest filename -> URL.
    header_urls: dict[str, str] = field(default_factory=dict)

    # Filename of the primary shared library live_stt/session.py's runtime
    # dispatch points LD_LIBRARY_PATH at, relative to the installed
    # directory's top level (or "venv/bin/python" for python_venv backends).
    lib_filename: str = ""

    # Subsystem category for UI grouping and hardware-gating suggestions.
    category: str = "asr"  # "asr" | "diarization" | "tts"

    # Minimum CUDA hardware requirements enforced by LS-20 activation gating
    # (0 / 0.0 = no extra floor beyond having a CUDA GPU).
    min_vram_mb: int = 0
    min_compute_cap: float = 0.0

    # Whether periodic auto-upgrade installs this backend when NOT yet installed
    # locally. Heavy opt-in GPU TTS venvs set this False so enabling
    # auto_upgrade_enabled on an ASR box never pulls 15+ GB of unused ML wheels;
    # once installed, a pinned version bump is still eligible for upgrade.
    auto_upgrade: bool = True

    # Wired into worker/CMakeLists.txt's build / live_stt/session.py's
    # runtime dispatch today, vs. registered-and-fetchable-but-not-yet-
    # consumed by anything.
    wired: bool = False

    # Optional install-identity override. By default the on-disk directory and
    # the installed_backends `version` column are `tag` (github_release) or
    # `image_digest` (oci_image). Set this when two DIFFERENT artifacts share
    # one upstream tag: the installer treats "this version already installed"
    # as a no-op, so a re-pointed asset under an unchanged tag would never
    # replace what is on disk. `tag` still drives the download URL.
    version: str = ""

    @property
    def pinned_version(self) -> str:
        """The one string identifying which pinned build this spec is --
        `tag` for github_release, `image_digest` for oci_image (which has
        no tag at all, deliberately: see this module's docstring on why
        oci_image entries pin by digest, not a floating tag). Used as the
        `version` column in installed_backends and everywhere else that
        needs "the identity of what's pinned" without caring which source
        type produced it.
        """
        return self.version or self.tag or self.image_digest


BACKENDS: dict[tuple[str, str], BackendSpec] = {
    ("parakeet", "cpu"): BackendSpec(
        engine="parakeet",
        flavor="cpu",
        source="github_release",
        repo="mudler/parakeet.cpp",
        tag="v0.5.0",
        asset_filename="parakeet-v0.5.0-lib-linux-cpu-x64.tar.gz",
        sha256="07cc1095924a134fe5dc7e6e44247fea4eada70ba56a663f73281b96da0624f2",
        lib_filename="libparakeet.so",
        wired=True,
    ),
    ("parakeet", "cuda"): BackendSpec(
        engine="parakeet",
        flavor="cuda",
        source="github_release",
        repo="mudler/parakeet.cpp",
        tag="v0.5.0",
        asset_filename="parakeet-v0.5.0-lib-linux-cuda12-x64.tar.gz",
        sha256="7c3a151793050436386b2699ad025ae96713f34e8a070a9f2029c39d57162ec1",
        # Same upstream tag as the earlier CUDA 13 asset this entry used to point
        # at (which dropped Pascal -- see CLAUDE.md), so without a distinct label
        # a deployment that already had "v0.5.0" installed could never pick up
        # the CUDA 12 build: install() is a no-op for an installed version.
        version="v0.5.0-cuda12",
        lib_filename="libparakeet.so",
        wired=True,
    ),
    ("whisper", "cpu"): BackendSpec(
        engine="whisper",
        flavor="cpu",
        source="github_release",
        repo="ggerganov/whisper.cpp",
        tag="b5130",
        asset_filename="whisper-bin-ubuntu-x64.tar.gz",
        sha256="53e7fd8b5764edad916b8848dd0af6abb1ff1d3b86c899e79c78652412536c32",
        header_urls=dict(_WHISPER_HEADER_URLS),
        lib_filename="libwhisper.so",
        wired=True,
    ),
    # CUDA 12 build (scripts/whisper-cuda12.Dockerfile, scripts/build_whisper_cuda12.sh),
    # SASS for sm_61/75/80/86 -- ONE artifact for the Quadro P1000 and the RTX 3090.
    # Replaces ghcr.io/ggml-org/whisper.cpp:main-cuda, which is CUDA 13 / sm_75+ only
    # (CUDA 13 dropped Pascal) and crashed with "no kernel image is available" on a
    # P1000. whisper.cpp publishes no CUDA 12 artifact, hence our own release asset.
    # To bump: rebuild, upload the tarball to the release below, update sha256.
    ("whisper", "cuda"): BackendSpec(
        engine="whisper",
        flavor="cuda",
        source="github_release",
        repo="stone-shi-org/live-stt",
        tag="backend-whisper-v1.9.4-cuda12",
        asset_filename="whisper-v1.9.4-lib-linux-cuda12-x64.tar.gz",
        sha256="a02eef7dd09af6920b7369816d266bef766ee2649eecbbab7f3c30797dd91b62",
        header_urls=dict(_WHISPER_HEADER_URLS),
        lib_filename="libwhisper.so",
        wired=True,
    ),
    # NeMo-Speech.cpp's `nemo-speech serve` (LS-19 / LS-20): the sidecar that
    # serves Nemotron-3.5-Transcribe-30B-A4B for speaker-attributed post-call
    # transcripts (live_stt/nemotron.py). Not linked by any worker -- run as a
    # child process from <install dir>/bin/nemo-speech, whose RPATH is
    # $ORIGIN/../lib.
    # - cpu (LS-20): x86-64-v3 (AVX2) build, verified on homesrv (Ryzen 9
    #   5900XT, 16 threads).
    # - cuda (LS-19): bundles its own cudart/cuBLAS 12 (CUDA 12.8.1, includes
    #   86-real); needs only the driver's libcuda.so.1. Verified to run inside
    #   the live-stt image under --memory 20g on homesrv3.
    ("nemo_speech", "cpu"): BackendSpec(
        engine="nemo_speech",
        flavor="cpu",
        source="github_release",
        repo="NVIDIA/NeMo-Speech.cpp",
        tag="v0.3.0",
        asset_filename="nemo-speech-0.3.0-linux-x86_64-cpu.tar.gz",
        sha256="255f12b722ab15b2a38a51cf125d56e3fa97058b528f7e895b39d6a473deb06e",
        lib_filename="bin/nemo-speech",
        wired=True,
    ),
    ("nemo_speech", "cuda"): BackendSpec(
        engine="nemo_speech",
        flavor="cuda",
        source="github_release",
        repo="NVIDIA/NeMo-Speech.cpp",
        tag="v0.3.0",
        asset_filename="nemo-speech-0.3.0-linux-x86_64-cuda.tar.gz",
        sha256="eca00a1f67d3ca200ddba11dd71c4f3d67e044cc0939d17d073978e40b995917",
        lib_filename="bin/nemo-speech",
        category="diarization",
        wired=True,
    ),
    # --- LS-21: 6 RTX-3090-class GPU TTS sidecar engines (isolated per-engine venvs) ---
    ("orpheus", "cuda"): BackendSpec(
        engine="orpheus",
        flavor="cuda",
        source="python_venv",
        repo="canopylabs/orpheus-3b-0.1-ft",
        tag="v1-cu126",
        requirements_file="requirements-tts-orpheus.txt",
        lib_filename="venv/bin/python",
        category="tts",
        min_vram_mb=10000,
        min_compute_cap=8.0,
        auto_upgrade=False,
        wired=True,
    ),
    ("qwen3_tts", "cuda"): BackendSpec(
        engine="qwen3_tts",
        flavor="cuda",
        source="python_venv",
        repo="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        tag="v1-cu126",
        requirements_file="requirements-tts-qwen3.txt",
        lib_filename="venv/bin/python",
        category="tts",
        min_vram_mb=8000,
        min_compute_cap=8.0,
        auto_upgrade=False,
        wired=True,
    ),
    ("chatterbox", "cuda"): BackendSpec(
        engine="chatterbox",
        flavor="cuda",
        source="python_venv",
        repo="ResembleAI/chatterbox",
        tag="v1-cu126",
        requirements_file="requirements-tts-chatterbox.txt",
        lib_filename="venv/bin/python",
        category="tts",
        min_vram_mb=8000,
        min_compute_cap=8.0,
        auto_upgrade=False,
        wired=True,
    ),
    ("dia", "cuda"): BackendSpec(
        engine="dia",
        flavor="cuda",
        source="python_venv",
        repo="nari-labs/Dia-1.6B-0626",
        tag="v1-cu126",
        requirements_file="requirements-tts-dia.txt",
        lib_filename="venv/bin/python",
        category="tts",
        min_vram_mb=8000,
        min_compute_cap=8.0,
        auto_upgrade=False,
        wired=True,
    ),
    ("moss_ttsd", "cuda"): BackendSpec(
        engine="moss_ttsd",
        flavor="cuda",
        source="python_venv",
        repo="OpenMOSS-Team/MOSS-TTSD-v1.0",
        tag="v1-cu126",
        requirements_file="requirements-tts-moss-ttsd.txt",
        lib_filename="venv/bin/python",
        category="tts",
        min_vram_mb=22000,
        min_compute_cap=8.0,
        auto_upgrade=False,
        wired=True,
    ),
    ("vibevoice", "cuda"): BackendSpec(
        engine="vibevoice",
        flavor="cuda",
        source="python_venv",
        repo="vibevoice/VibeVoice-7B-hf",
        tag="v1-cu126",
        requirements_file="requirements-tts-vibevoice.txt",
        lib_filename="venv/bin/python",
        category="tts",
        min_vram_mb=20000,
        min_compute_cap=8.0,
        auto_upgrade=False,
        wired=True,
    ),
}


# live_stt/models.py's ModelSpec.engine value "parakeet_tdt" (the batch
# Parakeet TDT worker, live_stt_worker_parakeet_tdt) is a DIFFERENT worker
# BINARY from the streaming "parakeet" engine but links against the exact
# SAME underlying library (worker/CMakeLists.txt: both executables link
# the same `parakeet` CMake target) -- so it deliberately has no separate
# registry entry of its own; it reuses "parakeet"'s. Resolving/installing/
# activating a backend for either engine name is meant to affect both
# worker binaries identically. See live_stt/session.py's dispatch and
# live_stt/backends/installer.py's get_active_lib_dir (both apply this
# alias) for where this actually takes effect.
ENGINE_ALIASES: dict[str, str] = {"parakeet_tdt": "parakeet"}


def canonical_engine(engine: str) -> str:
    return ENGINE_ALIASES.get(engine, engine)


def resolve(engine: str, flavor: str) -> BackendSpec:
    engine = canonical_engine(engine)
    try:
        return BACKENDS[(engine, flavor)]
    except KeyError as exc:
        raise KeyError(
            f"no registered backend for engine={engine!r} flavor={flavor!r}; "
            f"available: {sorted(BACKENDS)}"
        ) from exc


def available_flavors(engine: str) -> list[str]:
    engine = canonical_engine(engine)
    return sorted(flavor for (e, flavor) in BACKENDS if e == engine)
