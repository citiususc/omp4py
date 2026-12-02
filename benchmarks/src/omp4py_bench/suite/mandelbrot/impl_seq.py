"""Mandelbrot, sequential."""


def run(state: dict) -> tuple[int, int]:
    n, max_iter = state["n"], state["max_iter"]
    step = 2.5 / n
    total = 0
    inside = 0
    for py in range(n):
        ci = -1.25 + py * step
        for px in range(n):
            cr = -2.0 + px * step
            zr = 0.0
            zi = 0.0
            it = 0
            while it < max_iter and zr * zr + zi * zi <= 4.0:
                t = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = t
                it += 1
            total += it
            if it == max_iter:
                inside += 1
    return total, inside
