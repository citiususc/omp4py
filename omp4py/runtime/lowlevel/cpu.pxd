cdef extern from *:
    """
    #if defined(_WIN32)
        #include <windows.h>

        static CYTHON_INLINE void omp4py_cpu_yield(void) {
            SwitchToThread();
        }
    #else
        #include <sched.h>

        static CYTHON_INLINE void omp4py_cpu_yield(void) {
            sched_yield();
        }
    #endif
    """
    # Let another thread use the processor of the calling thread, if there is one that is ready to run
    void cpu_yield "omp4py_cpu_yield"() noexcept nogil
