"""Fibonacci, sequential recursion."""


def _fib(n):
    if n < 2:
        return n
    return _fib(n - 1) + _fib(n - 2)


def run(state: dict) -> int:
    return _fib(state["n"])
