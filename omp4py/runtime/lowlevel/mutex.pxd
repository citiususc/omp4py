import cython
cimport omp4py.runtime.lowlevel.threadlocalh  # thread_local keyword
from omp4py.runtime.lowlevel.numeric cimport pyint


cdef extern from "Python.h":
    """
    #if PY_MINOR_VERSION > 13
        typedef struct { // Python private API
            uint8_t v;
        } _PyEvent;
        #define PyEvent _PyEvent
    #else
        #define Py_BUILD_CORE 1
        #include <internal/pycore_lock.h>
    #endif
    """
    ctypedef struct PyMutex:
        pass

    ctypedef struct PyEvent:
        pass


cdef void owner_set(object owner) noexcept


cdef object owner_get()


@cython.final
cdef class Mutex:
    cdef PyMutex _mutex

    @staticmethod
    cdef Mutex new()

    cdef void lock(self) noexcept

    cdef void unlock(self) noexcept

    cdef bint test(self) noexcept

    cdef bint locked(self) noexcept


@cython.final
cdef class RMutex:
    cdef PyMutex _mutex
    cdef object _own
    cdef pyint _level

    @staticmethod
    cdef RMutex new()

    cdef bint lock(self) noexcept

    cdef void unlock(self) noexcept

    cdef int test(self) noexcept

    cdef pyint level(self) noexcept

    cdef bint locked(self) noexcept

    cdef bint owned(self) noexcept


@cython.final
cdef class Event:
    cdef PyEvent _event

    @staticmethod
    cdef Event new()

    cdef void wait(self) noexcept

    cdef void notify(self) noexcept
