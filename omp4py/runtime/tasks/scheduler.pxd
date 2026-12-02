from omp4py.runtime.lowlevel.numeric cimport pyint
from omp4py.runtime.tasks.context cimport TaskContext
from omp4py.runtime.workqueue.team cimport Team

cdef pyint MAX_DEPTH

cpdef void spawn(object f, bint undeferred, bint is_final, pyint priority, bint untied)

cpdef void taskwait()

cpdef void taskyield()

cdef void barrier_wait(TaskContext ctx) except *

cdef void _run_tasks(TaskContext ctx, Team team, pyint number) except *
