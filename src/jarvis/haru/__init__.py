"""Haru-4B pilot support: a separate ``harud`` helper process + Qt adapter.

The helper (this package, run with ``python -m jarvis.haru``) owns the MLX
model and the DuplexSession. The Qt app owns 24 kHz capture/playback and the
UI, and talks to the helper over loopback JSON-lines. The pilot is opt-in via
``app.haru.enabled``; with it false nothing here is imported or started.

See ``docs/research/haru-pilot-plan.md`` for the architecture, acceptance
criteria and the explicit out-of-scope list (no tools, no assistant turns).
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]