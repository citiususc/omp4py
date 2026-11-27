cimport cython
from omp4py.runtime.icvs cimport Data
from omp4py.runtime.lowlevel.numeric cimport pyint
from omp4py.runtime.lowlevel cimport threadlocal # omp4py_threadlocal_get
from omp4py.runtime.tasks.task cimport Task, TPrivRef

@cython.final
cdef class TaskContext:
    cdef Data icvs
    cdef Task task
    cdef pyint thread_num
    cdef pyint depth
    cdef list[TPrivRef] tpvars
    cdef list[list[TPrivRef]] all_tpvars

    @staticmethod
    cdef TaskContext new(Task task, list[TPrivRef] tpvars)

    cdef void push(self, Task task)

    cdef Data own_icvs(self)

    cdef void pop(self)


@cython.final
cdef class ImplicitTask(Task):

    @staticmethod
    cdef ImplicitTask new()


cdef void context_init()

cdef extern from *:
    # Redefine omp_ctx as a direct call to C function.
    cdef TaskContext omp_ctx "omp4py_threadlocal_get"()
