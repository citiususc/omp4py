cimport cython

from omp4py.runtime.lowlevel.numeric cimport pyint
from omp4py.runtime.tasks.context cimport TaskContext
from omp4py.runtime.tasks.task cimport Task


@cython.final
cdef class ExplicitTask(Task):
    cdef object f
    cdef Task parent
    cdef pyint priority

    @staticmethod
    cdef ExplicitTask new(TaskContext ctx, object f, bint is_final, pyint priority)


cdef void execute(TaskContext ctx, ExplicitTask task) except *

cdef void finish(ExplicitTask task) noexcept
