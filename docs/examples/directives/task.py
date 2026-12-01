from omp4py import *


@omp
def square_later(n, out):
    with omp("task"):                      # an orphaned task: it joins the team that calls the function
        out.append(n * n)


@omp
def squares():
    out = []
    with omp("parallel num_threads(4)"):
        with omp("single"):                # one thread creates the tasks, the team executes them
            for n in range(10):
                square_later(n, out)
            omp("taskwait")                # wait until the 10 tasks have finished
    return sorted(out)


print(squares())
