"""The timing routines of the standard (OpenMP 4.5, section 3.4): a portable wall clock timer.

`omp_get_wtime` returns the elapsed wall clock time in seconds since some moment in the past, which is arbitrary but
does not change while the program runs, so the difference of two calls is the time between them. `omp_get_wtick`
returns the precision of that timer.
"""

from omp4py import omp_get_wtick, omp_get_wtime
from test.helpers import omp_function


def test_omp_get_wtime_returns_a_number_of_seconds():
    """omp_get_wtime returns a non-negative float, the elapsed wall clock time in seconds."""
    assert isinstance(omp_get_wtime(), float)
    assert omp_get_wtime() >= 0


def test_the_time_does_not_go_back():
    """The timer is monotonic: successive omp_get_wtime calls never return a smaller value."""
    previous = omp_get_wtime()
    for _ in range(20000):
        current = omp_get_wtime()
        assert current >= previous
        previous = current


def test_a_call_gives_a_greater_time_than_the_previous_one():
    """The clock does advance: after waiting for a tick, omp_get_wtime returns a strictly greater value."""
    start = omp_get_wtime()
    while omp_get_wtime() == start:  # the clock has a precision: wait until it ticks
        pass
    assert omp_get_wtime() > start


def test_omp_get_wtick_is_a_precision_in_seconds():
    """omp_get_wtick returns a positive float below a tenth of a second, the timer precision."""
    tick = omp_get_wtick()
    assert isinstance(tick, float)
    assert 0 < tick < 0.1


def test_the_precision_is_enough_to_tell_two_times_apart():
    """The smallest observed difference between two readings is not below half the advertised tick."""
    tick = omp_get_wtick()
    start = omp_get_wtime()
    elapsed = 0.0
    while elapsed == 0.0:  # the clock ticks
        elapsed = omp_get_wtime() - start
    assert elapsed >= tick / 2


def test_every_thread_of_a_region_can_measure_time():
    """Each thread of a region can use omp_get_wtime on its own and gets a sane elapsed time."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(3)"):
                start = omp_get_wtime()
                x = 0
                for i in range(20000):
                    x += i
                out.append(omp_get_wtime() - start)
        """,
    )
    out = []
    f(out)
    assert len(out) == 3
    assert all(0 <= elapsed < 60 for elapsed in out)
