"""Walk of the maze with OMP4Py and types: same algorithm as `impl_omp4py`, with C integers and memoryviews.

The grid is an `int8` memoryview (`cython.schar[:, :]`), the counters are C integers and the result counters a
`longlong` memoryview, so the walk and the test of the neighbours compile to plain C. The locals of `_walk` are
declared at the top: every task has its own call of the function, so they are private to the task.
"""

import cython
import numpy as np
from omp4py import omp

from omp4py_bench.core.options import CYTHON, TYPED, compile_enabled


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _walk(
    grid: cython.schar[:, :],
    r: cython.int,
    c: cython.int,
    back0: cython.int,
    depth: cython.int,
    grain: cython.int,
    target: cython.int,
    stats: cython.longlong[:],
):
    k: cython.int = 0
    q: cython.int
    state: cython.int
    back: cython.int
    branches: cython.int
    nr: cython.int
    nc: cython.int
    root: cython.int = depth
    since: cython.int = 0
    visited: cython.longlong = 0
    descended: cython.bint
    first: cython.bint
    grid[r, c] = back0 + 3
    while True:
        state = grid[r, c]
        back = (state & 7) - 3
        if k == 0:
            visited += 1
            since += 1
            if r == target and c == target:
                stats[1] = depth
            if since >= grain:
                branches = 0
                for q in range(4):
                    if q != back and grid[r + (q - 1) * (1 - q % 2), c + (2 - q) * (q % 2)] == 0:
                        branches += 1
                if branches >= 2:
                    first = True
                    for q in range(4):
                        if q != back and grid[r + (q - 1) * (1 - q % 2), c + (2 - q) * (q % 2)] == 0:
                            if first:
                                first = False
                            else:
                                with omp("task firstprivate(r, c, q, depth)"):
                                    _walk(grid, r + (q - 1) * (1 - q % 2), c + (2 - q) * (q % 2),
                                          (q + 2) % 4, depth + 1, grain, target, stats)
                    grid[r, c] = state + 8
                    since = 0
        elif state & 8:
            k = 4
        descended = False
        while k < 4:
            if k != back:
                nr = r + (k - 1) * (1 - k % 2)
                nc = c + (2 - k) * (k % 2)
                if grid[nr, nc] == 0:
                    grid[nr, nc] = (k + 2) % 4 + 3
                    r = nr
                    c = nc
                    depth += 1
                    k = 0
                    descended = True
                    break
            k += 1
        if not descended:
            grid[r, c] = 0
            if depth == root:
                break
            r += (back - 1) * (1 - back % 2)
            c += (2 - back) * (back % 2)
            depth -= 1
            k = (back + 2) % 4 + 1
    with omp("critical"):
        stats[0] += visited


@omp(compile=compile_enabled(), **CYTHON, compiler_args=TYPED)
def _maze(grid: cython.schar[:, :], grain: cython.int):
    target: cython.int = grid.shape[0] - 2
    stats: cython.longlong[:] = np.zeros(2, dtype=np.int64)
    stats[1] = -1
    with omp("parallel"):
        with omp("single"):
            _walk(grid, 1, 1, -1, 0, grain, target, stats)
    return int(stats[1]), int(stats[0])


def run(state: dict) -> tuple[int, int]:
    return _maze(state["grid"], state["grain"])
