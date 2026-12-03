cdef extern from *:
    """
    #if defined(_WIN32)
        #include <windows.h>
        #define OMP4PY_SYSTEM_YIELD() SwitchToThread()
    #else
        #include <sched.h>
        #define OMP4PY_SYSTEM_YIELD() sched_yield()
    #endif

    // They detach the thread state, as a `with nogil` block does: the world cannot be stopped (garbage collection) while
    // a thread that waits in C code is attached.
    static CYTHON_INLINE void omp4py_cpu_yield(void) {
        PyThreadState *state = PyEval_SaveThread();
        OMP4PY_SYSTEM_YIELD();
        PyEval_RestoreThread(state);
    }

    static CYTHON_INLINE void omp4py_cpu_safepoint(void) {
        PyThreadState *state = PyEval_SaveThread();
        PyEval_RestoreThread(state);
    }
    """
    # Let another thread use the processor of the calling thread, if there is one that is ready to run
    void cpu_yield "omp4py_cpu_yield"() noexcept

    # Let a stop-the-world of the interpreter go on
    void cpu_safepoint "omp4py_cpu_safepoint"() noexcept
