from omp4py import *


@omp
def counter(n):
    lock = omp_lock_t()
    omp_init_lock(lock)
    total = [0]
    with omp("parallel num_threads(4)"):
        with omp("single"):
            for _ in range(n):
                with omp("task"):
                    while not omp_test_lock(lock):
                        omp("taskyield")           # let this thread run other tasks while it waits for the lock
                    total[0] += 1
                    omp_unset_lock(lock)
    omp_destroy_lock(lock)
    return total[0]


print(counter(40))
