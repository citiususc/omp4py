"""CPU control of the `omp4py` runtime.

This module has `cpu_yield`, which a thread that waits for work uses to let another thread run on its processor for a
while before it goes to sleep.

In pure Python mode it uses `time.sleep(0)`. In the compiled runtime the `.pxd` file defines it in C (`SwitchToThread`
in Windows and `sched_yield` in the other systems), so it is one system call and has no Python code in it.
"""

from __future__ import annotations

import time

# BEGIN_CYTHON_IGNORE
__all__ = ["cpu_yield"]


def cpu_yield() -> None:
    """Let another thread use the processor of the calling thread, if there is one that is ready to run."""
    time.sleep(0)


# END_CYTHON_IGNORE
