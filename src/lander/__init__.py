"""resilient-lunar-lander: fault-tolerant lunar landing with DQN implemented from scratch."""

import contextlib
import sys

__version__ = "0.1.0"

# Windows consoles often use a legacy code page (e.g. cp1252/cp1254) that cannot encode
# characters such as "Δ" or "≥". Replace them instead of crashing a long-running script.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        with contextlib.suppress(OSError, ValueError):
            _stream.reconfigure(errors="replace")
