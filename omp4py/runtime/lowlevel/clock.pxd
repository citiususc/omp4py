from omp4py.runtime.lowlevel.numeric cimport pyfloat

cdef extern from *:
    """
    #if defined(_WIN32)
        #include <windows.h>

        static CYTHON_INLINE long long omp4py_clock_frequency(void) {
            static long long frequency = 0;  // it does not change while the system runs: every thread computes the same value
            if (frequency == 0) {
                LARGE_INTEGER f;
                QueryPerformanceFrequency(&f);
                frequency = f.QuadPart;
            }
            return frequency;
        }

        static CYTHON_INLINE double omp4py_wtime(void) {
            LARGE_INTEGER counter;
            long long frequency = omp4py_clock_frequency();
            QueryPerformanceCounter(&counter);
            // the seconds and the rest of the division apart, so a long uptime does not take precision from the ticks
            return (double) (counter.QuadPart / frequency) + (double) (counter.QuadPart % frequency) / (double) frequency;
        }

        static CYTHON_INLINE double omp4py_wtick(void) {
            return 1.0 / (double) omp4py_clock_frequency();
        }
    #else
        #include <time.h>

        static CYTHON_INLINE double omp4py_wtime(void) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
        }

        static CYTHON_INLINE double omp4py_wtick(void) {
            struct timespec ts;
            clock_getres(CLOCK_MONOTONIC, &ts);
            return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
        }
    #endif
    """
    # Seconds since some moment in the past, from the monotonic clock of the system
    pyfloat wtime "omp4py_wtime"() noexcept nogil

    # Seconds between two ticks of that clock
    pyfloat wtick "omp4py_wtick"() noexcept nogil
