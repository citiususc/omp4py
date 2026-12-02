from omp4py import *

counter = [0]
lock = omp_lock_t()
omp_init_lock(lock)


@omp
def count():
    with omp("parallel num_threads(4)"):
        for _ in range(1000):
            omp_set_lock(lock)
            counter[0] += 1
            omp_unset_lock(lock)


start = omp_get_wtime()
count()
elapsed = omp_get_wtime() - start
omp_destroy_lock(lock)

print("counter:", counter[0])
print("timer works:", elapsed >= 0, "| precision under 1 ms:", omp_get_wtick() < 1e-3)

nest = omp_nest_lock_t()
omp_init_nest_lock(nest)
print("nesting count:", omp_test_nest_lock(nest), omp_test_nest_lock(nest))
omp_unset_nest_lock(nest)
omp_unset_nest_lock(nest)
