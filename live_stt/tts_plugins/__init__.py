"""Isolated per-engine GPU TTS sidecar plugins (LS-21).

Each plugin module in this package is loaded inside its engine's own isolated
Python virtualenv by ``live_stt/tts_sidecar_server.py`` and must only depend on
the Python standard library plus that engine's pinned requirements file --
never on ``grpc``, ``pydantic``, or other server-side packages.
"""
