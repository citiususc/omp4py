"""Longest Collatz chain, sequential."""


def run(state: dict) -> tuple[int, int]:
    best = 0
    for start in range(1, state["n"]):
        x = start
        terms = 1
        while x != 1:
            if x % 2 == 0:
                x = x // 2
            else:
                x = 3 * x + 1
            terms += 1
        key = terms * 4294967296 + (4294967295 - start)
        if key > best:
            best = key
    return 4294967295 - best % 4294967296, best // 4294967296
