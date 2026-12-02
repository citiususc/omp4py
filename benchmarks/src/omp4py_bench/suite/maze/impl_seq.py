"""Walk of the maze, sequential: an iterative depth-first search of the whole tree.

The directions are 0 up, 1 right, 2 down, 3 left. `scratch` holds, for each cell that has been entered, the direction
it was entered from plus one (the way back); the next direction to try is a local variable that is recomputed when the
walk comes back to a cell. The sequential reference works on `bytearray`s (indexing a numpy array item by item is much
slower in plain Python) with the cell as a flat index.
"""


def prepare(inputs: dict) -> dict:
    grid = inputs["grid"]
    return {"grid": bytearray(grid.tobytes()), "scratch": bytearray(grid.size), "width": grid.shape[1]}


def run(state: dict) -> tuple[int, int]:
    grid, scratch, width = state["grid"], state["scratch"], state["width"]
    step = (-width, 1, width, -1)
    target = len(grid) - width - 2
    cell = width + 1
    k = 0
    depth = 0
    visited = 0
    length = -1
    scratch[cell] = 0
    while True:
        back = scratch[cell] - 1
        if k == 0:
            visited += 1
            if cell == target:
                length = depth
        descended = False
        while k < 4:
            if k != back:
                other = cell + step[k]
                if grid[other] == 0:
                    scratch[other] = (k + 2) % 4 + 1
                    cell = other
                    depth += 1
                    k = 0
                    descended = True
                    break
            k += 1
        if not descended:
            if back < 0:
                break
            cell += step[back]
            depth -= 1
            k = (back + 2) % 4 + 1
    return length, visited
