"""Pi, sequential: the reference that the other implementations are compared with."""


def run(state: dict) -> float:
    n = state["n"]
    w = 1.0 / n
    total = 0.0
    for i in range(n):
        x = (i + 0.5) * w
        total += 4.0 / (1.0 + x * x)
    return total * w
