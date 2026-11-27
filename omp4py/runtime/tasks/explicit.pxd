cimport cython

from omp4py.runtime.lowlevel.numeric cimport pyint
from omp4py.runtime.tasks.context cimport TaskContext
from omp4py.runtime.tasks.task cimport Task


@cython.final
cdef class ExplicitTask(Task):
    cdef object f
    cdef Task parent
    cdef pyint priority

    cpdef bint descends_from(self, Task ancestor)

    @staticmethod
    cdef ExplicitTask new(TaskContext ctx, object f, bint is_final, pyint priority)


cdef bint _descends(ExplicitTask task, Task ancestor)

cdef void execute(TaskContext ctx, ExplicitTask task) except *

cdef void finish(ExplicitTask task) noexcept
