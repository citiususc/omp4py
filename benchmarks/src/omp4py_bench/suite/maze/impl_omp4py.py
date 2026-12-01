"""Walk of the maze with OMP4Py, without types: tasks that split off the branches of a junction.

`_walk` explores the sub-tree that starts at a cell with an iterative depth-first search (see `impl_seq`). The maze
is the only memory it needs: the cells that the walk is in hold the way back (`direction + 3`, plus 8 if the other
branches of the junction were given to tasks) and are set to 0 again when the walk leaves them, so the grid is as it
was at the end and can be walked again. After `grain` cells, the walk gives all the branches of the next junction but
one to new tasks and goes on with the other: the tasks are as big as `grain` at least (a sub-tree of a few cells does
not get a task), however unbalanced the maze is. The positions and the depth of the task are `firstprivate`, because
the loop that creates the tasks changes `q` and the walk changes the others. Every walk adds the cells that it
visited to the shared counter in a `critical` block (once per task), and the walk that reaches the exit writes the
depth: nobody else writes it, so there is no race. The tasks never wait: the end of the `parallel` region does.

`int(...)` around the cell: a numpy `int8` plus a Python int stays an `int8` and overflows.
"""

import numpy as np
from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _walk(grid, r, c, back0, depth, grain, target, stats):
    grid[r, c] = back0 + 3
    root = depth
    k = 0
    since = 0
    visited = 0
    while True:
        state = int(grid[r, c])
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


@omp(compile=compile_enabled())
def _maze(grid, grain):
    target = grid.shape[0] - 2
    stats = np.zeros(2, dtype=np.int64)
    stats[1] = -1
    with omp("parallel"):
        with omp("single"):
            _walk(grid, 1, 1, -1, 0, grain, target, stats)
    return int(stats[1]), int(stats[0])


def run(state: dict) -> tuple[int, int]:
    return _maze(state["grid"], state["grain"])
