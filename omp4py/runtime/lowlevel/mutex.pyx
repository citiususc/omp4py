"""Compiled synchronization primitives used by the `omp4py` runtime.

This module provides the compiled implementation of the basic
synchronization primitives used by the `omp4py` runtime. It relies on
low-level synchronization objects from CPython's internal runtime,
including `PyMutex` and `PyEvent`, to implement efficient thread
synchronization.

The classes defined in this module (`Mutex`, `RMutex`, and `Event`)
expose the same interface as the pure Python runtime implementation,
but internally use CPython primitives instead of the `threading`
module. This allows synchronization operations to execute with lower
overhead in the compiled runtime.

These implementations are used when `omp4py` is compiled with Cython,
providing faster synchronization while keeping the same public API as
the pure Python runtime.
"""

from cpython.object cimport PyObject

from omp4py.runtime.lowlevel cimport threadlocal

cdef extern from *:
    """
    // Task that the calling thread is executing: a borrowed reference, which is valid while the task runs. The owner
    // of an `RMutex` is the task, and whoever changes the current task keeps this variable up to date.
    static thread_local PyObject* omp4py_owner = NULL;

    #undef PyEvent
    #define Py_BUILD_CORE 1
    #include <internal/pycore_lock.h>

    int PyMutex_LockFast_(PyMutex *m){
        #if PY_MINOR_VERSION < 14
            return PyMutex_LockFast((uint8_t*)m);
        #else
            return PyMutex_LockFast(m);
        #endif
    }

    PyMutex PyMutex_Init_(){
        return (PyMutex){0};
    }

    PyEvent PyEvent_Init_(){
        return (PyEvent){0};
    }

    """

    PyObject* omp4py_owner

    PyMutex PyMutex_Init_()

    void PyMutex_Lock(PyMutex *m)

    int PyMutex_LockFast_(PyMutex *m)

    void PyMutex_Unlock(PyMutex *m)

    int PyMutex_IsLocked(PyMutex *m)

    PyEvent PyEvent_Init_()

    void _PyEvent_Notify(PyEvent *evt)

    void PyEvent_Wait(PyEvent *evt)


cdef void owner_set(object owner) noexcept:
    global omp4py_owner
    omp4py_owner = <PyObject*> owner


cdef inline PyObject* owner_ptr() noexcept:
    # A thread that has not run any task yet has no context: asking for it creates the context, which sets the owner.
    if omp4py_owner == NULL:
        threadlocal.threadlocal_get()
    return omp4py_owner


cdef object owner_get():
    return <object> owner_ptr()


cdef class Mutex:
    @staticmethod
    cdef Mutex new():
        m: Mutex = Mutex.__new__(Mutex)
        m._mutex = PyMutex_Init_()
        return m

    def __init__(self):
        raise ValueError("use new() class method")

    cdef void lock(self) noexcept:
        PyMutex_Lock(&self._mutex)

    cdef void unlock(self) noexcept:
        PyMutex_Unlock(&self._mutex)

    cdef bint test(self) noexcept:
        return PyMutex_LockFast_(&self._mutex)

    cdef bint locked(self) noexcept:
        return PyMutex_IsLocked(&self._mutex)

    def __enter__(self):
        self.lock()

    def __exit__(self, exc_type, exc_value, traceback):
        self.unlock()
        return False


cdef class RMutex:
    @staticmethod
    cdef RMutex new():
        m: RMutex = RMutex.__new__(RMutex)
        m._mutex = PyMutex_Init_()
        m._own = None
        m._level = 0
        return m

    def __init__(self):
        raise ValueError("use new() class method")

    cdef bint lock(self) noexcept:
        # The owner is the task that calls, which the context keeps in a thread-local variable (`owner_set`): its `env`,
        # the same object for the worksharing constructs of the task. The owners are compared by identity. Only
        # the owner can find itself in `_own`: it clears it before it releases the mutex. While the mutex is held it keeps
        # a reference to the owner, so no other object can take its place.
        cdef PyObject* env = owner_ptr()
        if <PyObject*> self._own == env:
            self._level += 1
            return True
        PyMutex_Lock(&self._mutex)
        self._own = <object> env
        self._level = 1
        return False

    cdef void unlock(self) noexcept:
        self._level -= 1
        if self._level == 0:
            self._own = None
            PyMutex_Unlock(&self._mutex)

    cdef int test(self) noexcept:
        cdef PyObject* env = owner_ptr()
        if <PyObject*> self._own == env:
            self._level += 1
            return 2
        if PyMutex_LockFast_(&self._mutex):
            self._own = <object> env
            self._level = 1
            return 1
        return 0

    cdef pyint level(self) noexcept:
        return self._level

    cdef bint locked(self) noexcept:
        return PyMutex_IsLocked(&self._mutex)

    cdef bint owned(self) noexcept:
        return <PyObject*> self._own == owner_ptr()


cdef class Event:
    @staticmethod
    cdef Event new():
        e: Event = Event.__new__(Event)
        e._event = PyEvent_Init_()
        return e

    def __init__(self):
        raise ValueError("use new() class method")

    cdef void wait(self) noexcept:
        PyEvent_Wait(&self._event)

    cdef void notify(self) noexcept:
        _PyEvent_Notify(&self._event)
