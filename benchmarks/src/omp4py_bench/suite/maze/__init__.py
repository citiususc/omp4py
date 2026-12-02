"""Maze: depth-first search of a perfect maze, with tasks for the branches of the maze.

A perfect maze has no loops: between two cells there is exactly one path, and the maze is a tree. The program walks
the whole tree from the top-left corner with a depth-first search and reports the length of the path to the
bottom-right corner (the unique path) and the number of cells that it visited (all of them). The result does not
depend on the order in which the branches are walked, so it is the same for every implementation and every number of
threads.

Parallelism: a depth-first search is sequential along a corridor, but every junction splits the maze into independent
sub-trees. Counting the junctions from the start (a depth cutoff) does not work: the first junctions of the path leave
almost all the maze below them, in one sequential task. So the cutoff is a grain: a walk that has visited `grain` cells
gives all the branches of its next junction but one to new `task`s (with `firstprivate` for the position and the depth
that the task starts with) and goes on with the remaining one. A sub-tree of less than `grain` cells never gets its own
task, and the large ones keep splitting. The tasks never wait for each other (the end of the `parallel` region
waits for all of them).

Differences from a naive version: the path is a depth counter (copying the path array at every step costs one
allocation per cell), the walk is iterative (recursion as deep as the longest path breaks the stack of a large maze),
there is no early exit (a shared "found" flag read by all the threads makes the work and the result change from run to
run), and the only memory besides the maze is the maze itself (the way back is written in the cells and erased when the
walk leaves them). The maze is generated here, fast and without a disk cache, as a random spanning tree (randomized
Prim, which gives many short branches; a depth-first generation gives one very long corridor with short dead ends,
which leaves little to run in parallel).

Layout: the grid has `2 * n + 1` rows and columns. The cells of the maze are the odd positions, the passages between
two cells are the even ones; 0 is open and 1 is a wall (the outer border is a wall, so the search needs no checks of
the limits); while the search runs, a cell that is being walked holds a value above 1. The search starts at (1, 1) and
ends at (2 * n - 1, 2 * n - 1). The path length is counted in grid steps.

Generation: Python is too slow to carve a maze of hundreds of millions of cells, so the maze of `n * n` cells is made
of square tiles of `tile * tile` cells. A few random tiles (made with randomized Prim) are placed in the grid
rotated or flipped at random, and the tiles are joined by one doorway each along the edges of a random spanning tree
of the grid of tiles. A tree of trees joined by single doorways is still a tree, so the maze is perfect.
"""

import random

import numpy as np

from omp4py_bench.core.benchmark import Benchmark

# n: cells per side. tile: cells per side of a tile. grain: cells walked before a task is split. seed: random seed.
# A class has about eight times the cells of the previous one (n is a multiple of the tile).
_CLASSES = {
    "S": {"n": 1152, "tile": 64, "grain": 4000, "seed": 1},
    "W": {"n": 3264, "tile": 64, "grain": 4000, "seed": 1},
    "A": {"n": 9216, "tile": 64, "grain": 4000, "seed": 1},
    "B": {"n": 26112, "tile": 64, "grain": 4000, "seed": 1},
    "C": {"n": 73728, "tile": 64, "grain": 4000, "seed": 1},
}
_POOL = 8  # different tiles that are combined in a maze

_expected: dict[tuple, int] = {}
_grids: dict[tuple, np.ndarray] = {}


def _neighbors(i: int, j: int, side: int) -> list[tuple[int, int]]:
    out = []
    if i > 0:
        out.append((i - 1, j))
    if i < side - 1:
        out.append((i + 1, j))
    if j > 0:
        out.append((i, j - 1))
    if j < side - 1:
        out.append((i, j + 1))
    return out


def _random_tree(side: int, rng: random.Random) -> list[tuple[int, int, int, int]]:
    """Random spanning tree of a `side x side` grid of cells (randomized Prim): its edges `(i, j, ni, nj)`."""
    in_tree = bytearray(side * side)
    in_frontier = bytearray(side * side)
    frontier = []
    edges = []

    def add(i: int, j: int) -> None:
        in_tree[i * side + j] = 1
        for ni, nj in _neighbors(i, j, side):
            if not in_tree[ni * side + nj] and not in_frontier[ni * side + nj]:
                in_frontier[ni * side + nj] = 1
                frontier.append(ni * side + nj)

    add(0, 0)
    while frontier:
        pick = rng.randrange(len(frontier))
        cell = frontier[pick]
        frontier[pick] = frontier[-1]
        frontier.pop()
        i, j = divmod(cell, side)
        ni, nj = rng.choice([(a, b) for a, b in _neighbors(i, j, side) if in_tree[a * side + b]])
        edges.append((i, j, ni, nj))
        add(i, j)
    return edges


def _tile(side: int, rng: random.Random) -> np.ndarray:
    """A perfect maze of `side x side` cells, as a grid of `2 * side - 1` rows and columns (0 open, 1 wall)."""
    width = 2 * side - 1
    grid = np.ones((width, width), dtype=np.int8)
    for i, j, ni, nj in _random_tree(side, rng):
        grid[2 * i, 2 * j] = 0
        grid[i + ni, j + nj] = 0
    grid[0, 0] = 0  # the first cell of the tree is never the far end of an edge
    return grid


def _make_inputs(params: dict) -> dict:
    n, tile, seed = params["n"], params["tile"], params["seed"]
    if n % tile:
        msg = f"n ({n}) must be a multiple of tile ({tile})"
        raise ValueError(msg)
    rng = random.Random(seed)
    tiles_per_side = n // tile
    pool = [_tile(tile, rng) for _ in range(_POOL)]
    width = 2 * tile - 1
    grid = np.ones((2 * n + 1, 2 * n + 1), dtype=np.int8)
    for ti in range(tiles_per_side):
        for tj in range(tiles_per_side):
            piece = np.rot90(pool[rng.randrange(_POOL)], rng.randrange(4))
            if rng.random() < 0.5:  # noqa: PLR2004
                piece = piece.T
            r, c = 1 + 2 * ti * tile, 1 + 2 * tj * tile
            grid[r : r + width, c : c + width] = piece
    # one doorway through the wall between two tiles, at a random cell of the edge, for each edge of a random tree
    for ti, tj, ni, nj in _random_tree(tiles_per_side, rng):
        offset = 2 * rng.randrange(tile)
        if ti == ni:  # side by side: the wall is a column
            grid[1 + 2 * ti * tile + offset, 2 * max(tj, nj) * tile] = 0
        else:  # one over the other: the wall is a row
            grid[2 * max(ti, ni) * tile, 1 + 2 * tj * tile + offset] = 0
    _grids.clear()
    _expected.clear()
    _grids[n, tile, seed] = grid
    return {"grid": grid, "grain": params["grain"]}


def _bfs_length(grid: np.ndarray) -> int:
    """Length of the path from (1, 1) to the opposite corner, by a breadth-first search by levels (in numpy)."""
    flat = grid.reshape(-1)
    width = grid.shape[1]
    target = (grid.shape[0] - 2) * width + grid.shape[1] - 2
    offsets = (-width, 1, width, -1)
    current = np.array([width + 1], dtype=np.int64)
    previous = np.array([-1], dtype=np.int64)
    steps = 0
    while current.size:
        if (current == target).any():
            return steps
        found, came = [], []
        for off in offsets:
            candidate = current + off
            ok = (flat[candidate] == 0) & (candidate != previous)
            found.append(candidate[ok])
            came.append(current[ok])
        current, previous = np.concatenate(found), np.concatenate(came)
        steps += 1
    return -1


def _check(result: tuple[int, int], params: dict) -> str | None:
    length, visited = result
    n = params["n"]
    if visited != 2 * n * n - 1:
        return f"{visited} cells visited, the maze has {2 * n * n - 1}"
    key = (n, params["tile"], params["seed"])
    if key in _grids:  # the maze of this process: the path length is checked with a different algorithm
        if key not in _expected:
            _expected[key] = _bfs_length(_grids[key])
        if length != _expected[key]:
            return f"the path has {_expected[key]} steps, not {length}"
    elif length < 4 * (n - 1) or length % 2:
        return f"impossible path length {length}"
    return None


BENCHMARK = Benchmark(
    name="maze",
    title="Maze (task per branch)",
    description="Depth-first search of a perfect maze that gives the branches of its junctions to tasks.",
    directives=("parallel", "single", "task", "firstprivate", "critical"),
    classes=_CLASSES,
    meanings={
        "n": "cells per side of the maze",
        "tile": "cells per side of the tiles that the maze is made of",
        "grain": "cells that a task walks before it hands the other branches of the next junction to new tasks",
        "seed": "seed of the maze",
    },
    memory=True,
    work=lambda params: params["n"] ** 2,
    make_inputs=_make_inputs,
    check=_check,
    summarize=lambda result: (int(result[0]), int(result[1])),
    show=lambda result: f"path of {result[0]:,} steps, {result[1]:,} cells visited",
    unsupported={
        "pyomp": "PyOMP 0.6.0 crashes (segmentation fault) with more than one thread when a task calls a function with "
        "an array (the shared maze), and the tasks of this benchmark have to walk the shared maze; tasks work only "
        "with scalar variables"
    },
)
