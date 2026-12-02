from omp4py import *


@omp
def fib(n):
    if n < 2:
        return n
    a = b = 0
    with omp("task shared(a)"):
        a = fib(n - 1)
    with omp("task shared(b)"):
        b = fib(n - 2)
    omp("taskwait")                        # a and b are ready only after this line
    return a + b


@omp
def run(n):
    result = []
    with omp("parallel num_threads(4)"):
        with omp("single"):
            result.append(fib(n))
    return result[0]


print(run(20))
