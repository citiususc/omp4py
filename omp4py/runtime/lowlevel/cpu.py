"""CPU control of the `omp4py` runtime.

This module has `cpu_yield`, which a thread that waits for work uses to let another thread run on its processor for a
while before it goes to sleep, and `cpu_safepoint`, which lets a stop-the-world of the interpreter go on.

In pure Python mode `cpu_yield` uses `time.sleep(0)` and `cpu_safepoint` does nothing. In the compiled runtime the `.pxd`
file defines them in C (`SwitchToThread` in Windows and `sched_yield` in the other systems).
"""

from __future__ import annotations

import time

# BEGIN_CYTHON_IGNORE
__all__ = ["cpu_safepoint", "cpu_yield"]


def cpu_yield() -> None:
    """Let another thread use the processor of the calling thread, if there is one that is ready to run."""
    time.sleep(0)


def cpu_safepoint() -> None:
    """Let a stop-the-world of the interpreter go on."""


# END_CYTHON_IGNORE
