cimport cython

from omp4py.runtime.lowlevel.mutex cimport Mutex, RMutex
from omp4py.runtime.lowlevel.numeric cimport pyint

ctypedef pyint omp_lock_hint_t
cdef omp_lock_hint_t omp_lock_hint_none
cdef omp_lock_hint_t omp_lock_hint_uncontended
cdef omp_lock_hint_t omp_lock_hint_contended
cdef omp_lock_hint_t omp_lock_hint_nonspeculative
cdef omp_lock_hint_t omp_lock_hint_speculative


@cython.final
cdef class omp_lock_t:
    cdef Mutex _mutex
    cdef object _owner


@cython.final
cdef class omp_nest_lock_t:
    cdef RMutex _mutex


cpdef void omp_init_lock(omp_lock_t lock)

cpdef void omp_init_nest_lock(omp_nest_lock_t lock)

cpdef void omp_init_lock_with_hint(omp_lock_t lock, omp_lock_hint_t hint)

cpdef void omp_init_nest_lock_with_hint(omp_nest_lock_t lock, omp_lock_hint_t hint)

cpdef void omp_destroy_lock(omp_lock_t lock)

cpdef void omp_destroy_nest_lock(omp_nest_lock_t lock)

cpdef void omp_set_lock(omp_lock_t lock)

cpdef void omp_set_nest_lock(omp_nest_lock_t lock)

cpdef void omp_unset_lock(omp_lock_t lock)

cpdef void omp_unset_nest_lock(omp_nest_lock_t lock)

cpdef bint omp_test_lock(omp_lock_t lock)

cpdef pyint omp_test_nest_lock(omp_nest_lock_t lock)
