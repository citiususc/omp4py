from omp4py.runtime.lowlevel.numeric cimport pyint

cdef extern from *:
    """
    #if defined(Py_GIL_DISABLED) && PY_VERSION_HEX >= 0x030E0000 && PY_VERSION_HEX < 0x03100000
        // Python 3.14 and 3.15, free-threaded: `tlbc_index` of the thread state is the copy of the bytecode that it runs
        #ifndef Py_BUILD_CORE
            #define Py_BUILD_CORE 1
        #endif
        #include <internal/pycore_tstate.h>

        static CYTHON_INLINE Py_ssize_t omp4py_tlbc_get(void) {
            return ((_PyThreadStateImpl *) PyThreadState_Get())->tlbc_index;
        }

        static CYTHON_INLINE void omp4py_tlbc_set(Py_ssize_t index) {
            ((_PyThreadStateImpl *) PyThreadState_Get())->tlbc_index = (int) index;
        }

        // Index for the main thread to use in a region. The first call creates a thread state that no thread runs and
        // keeps its index (CPython only keeps the copies of the indices of live thread states). It is never deleted:
        // the interpreter deletes it when it finishes. Returns -1 if it could not be created.
        static Py_ssize_t omp4py_tlbc_master(void) {
            static Py_ssize_t index = 0;  // 0: not created yet
            if (index == 0) {
                PyThreadState *state = PyThreadState_New(PyInterpreterState_Get());
                index = state == NULL ? -1 : (Py_ssize_t) ((_PyThreadStateImpl *) state)->tlbc_index;
            }
            return index;
        }
    #else
        static CYTHON_INLINE Py_ssize_t omp4py_tlbc_get(void) {
            return -1;
        }

        static CYTHON_INLINE void omp4py_tlbc_set(Py_ssize_t index) {
            (void) index;
        }

        static CYTHON_INLINE Py_ssize_t omp4py_tlbc_master(void) {
            return -1;
        }
    #endif
    """
    # Index of the copy of the bytecode that the calling thread runs: 0 is the original (the one of the main thread),
    # a positive number is a separate copy, -1 means that this interpreter has no copies.
    pyint tlbc_get "omp4py_tlbc_get"() noexcept

    # Change the copy that the calling thread runs from now on. The functions that are running keep their copy. The
    # index has to be one that a live thread state holds (see `tlbc_master`) or 0; it does nothing if there are no copies.
    void tlbc_set "omp4py_tlbc_set"(pyint index) noexcept

    # Index of the copy of the bytecode for the main thread to use in a parallel region. The first call creates it and
    # it is held until the program ends. -1 if there is none (other interpreters, or the state could not be created).
    pyint tlbc_master "omp4py_tlbc_master"() noexcept
