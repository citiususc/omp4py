"""The machinery of the suite: threads, sizes, the runner in its own process, the reports and the files of results."""

import json

import pytest

from omp4py_bench import cli, suite
from omp4py_bench.core import machine, report, results
from omp4py_bench.core.backends import BACKENDS
from omp4py_bench.core.runner import run_backend, run_benchmark
from omp4py_bench.core.sizing import choose_size


def test_the_thread_counts_are_one_the_powers_of_two_and_the_maximum():
    assert machine.thread_counts(1) == [1]
    assert machine.thread_counts(2) == [1, 2]
    assert machine.thread_counts(6) == [1, 2, 4, 6]
    assert machine.thread_counts(8) == [1, 2, 4, 8]
    assert machine.thread_counts(12) == [1, 2, 4, 8, 12]


def test_the_cores_can_be_given():
    physical, logical = machine.cores(3)
    assert physical == 3
    assert logical >= 3
    assert machine.cores()[0] >= 1


def test_the_machine_is_described():
    info = machine.describe()
    assert info["python"]
    assert isinstance(info["gil"], bool)
    assert "numpy" in info["packages"]


def test_the_sequential_backend_always_works():
    seq = BACKENDS["seq"]
    assert seq.check()
    assert not seq.parallel


def test_a_benchmark_runs_in_its_own_process_and_is_verified():
    bench = suite.get("pi")
    run, first = run_backend(bench, BACKENDS["seq"], bench.parameters("S"), [1], 1, False, "no", log=lambda _t: None)
    assert run.status == "ok"
    assert [m.threads for m in run.measures] == [1]
    assert first == pytest.approx(3.14159265, abs=1e-6)
    assert run.measures[0].error is None


def test_an_unsupported_implementation_is_not_started():
    bench = suite.get("pi-dynamic")
    run, first = run_backend(bench, BACKENDS["pyomp"], bench.parameters("S"), [1], 1, True, "no")
    assert run.status == "unsupported"
    assert "static" in run.reason
    assert first is None


def test_a_crash_is_a_failure_of_that_implementation_and_not_of_the_run(monkeypatch):
    bench = suite.get("pi")
    monkeypatch.setattr("omp4py_bench.core.runner.sys.executable", __import__("sys").executable)
    run, first = run_backend(bench, BACKENDS["seq"], {"n": "not a number", "schedule": "static", "chunk": 1}, [1], 1, False, "no", log=lambda _t: None)
    assert run.status == "failed"
    assert first is None
    assert run.reason


def test_a_run_compares_the_implementations_and_reports_them():
    bench = suite.get("collatz")
    backends = [BACKENDS["seq"], BACKENDS["pyomp"]]
    for backend in backends:
        backend.check()
    result = run_benchmark(bench, "S", bench.parameters("S", {"n": 3000}), [1, 2], backends, repeats=1, verify=False, log=lambda _t: None)
    assert result.backend("seq").status == "ok"
    assert result.backend("pyomp").status in {"unavailable", "ok"}
    text = report.benchmark_table(result)
    assert "sequential" in text
    assert report.benchmark_header(bench, "S", result.params).startswith("\n")


def test_the_size_that_fits_a_time_is_chosen_from_the_smallest_one():
    bench = suite.get("pi")
    seq = BACKENDS["seq"]
    seq.check()
    assert choose_size(bench, [seq], 1, 0.0001, "no", log=lambda _t: None) == "S"  # nothing fits: the smallest one
    chosen = choose_size(bench, [seq], 1, 10_000.0, "no", log=lambda _t: None)
    assert chosen == "C"  # everything fits


def test_the_results_are_saved_and_read_back(tmp_path):
    bench = suite.get("fib")
    seq = BACKENDS["seq"]
    seq.check()
    run = run_benchmark(bench, "S", bench.parameters("S"), [1], [seq], repeats=1, verify=False, log=lambda _t: None)
    path = tmp_path / "results.json"
    results.save(path, machine.describe(), [run])
    assert json.loads(path.read_text())["runs"][0]["name"] == "fib"
    info, runs = results.load(path)
    assert info["python"] == machine.describe()["python"]
    assert runs[0].backend("seq").measures[0].best == run.backend("seq").measures[0].best


def test_the_summary_says_when_there_is_nothing_to_summarize():
    assert "no results" in report.summary_table([])


def test_the_command_line_lists_runs_and_reports(tmp_path, capsys):
    cli.main(["list"])
    assert "Pi (static schedule)" in capsys.readouterr().out

    output = tmp_path / "seq.json"
    cli.main(["run", "pi", "fib", "--size", "S", "--backends", "seq", "--threads", "1", "--repeats", "1", "--quiet", "--cores", "1", "--output", str(output)])
    printed = capsys.readouterr().out
    assert "SUMMARY" in printed or "no results" in printed
    assert output.exists()

    cli.main(["report", str(output)])
    assert "pi" in capsys.readouterr().out


def test_the_command_line_refuses_what_it_does_not_know():
    with pytest.raises(SystemExit):
        cli.main(["run", "pi", "--backends", "nothing"])
    with pytest.raises(SystemExit):
        cli.main(["run", "pi", "--set", "wrong"])
    with pytest.raises(SystemExit):
        cli.main(["run", "--set", "nothing.n=1"])


def test_the_runs_with_another_number_of_mpi_processes_are_other_rows(tmp_path):
    bench = suite.get("fib")
    seq = BACKENDS["seq"]
    seq.check()
    one = run_benchmark(bench, "S", bench.parameters("S"), [1], [seq], repeats=1, verify=False, log=lambda _t: None)
    two = run_benchmark(bench, "S", bench.parameters("S"), [1], [seq], repeats=1, verify=False, log=lambda _t: None)
    two.ranks = 2
    table = report.summary_table([one, two])
    assert "fib " in table and "fib x2" in table
    path = tmp_path / "ranks.json"
    results.save(path, machine.describe(), [one, two])
    assert [run.ranks for run in results.load(path)[1]] == [1, 2]


def _run_with(backend_key, label, compiled, seconds):
    run = results.BenchmarkRun("pi", "Pi", "S", {"n": 10}, [1, 2])
    measures = [results.Measure(1, [seconds]), results.Measure(2, [seconds / 2])]
    run.backends.append(results.BackendRun(backend_key, label, measures=measures, compiled=compiled))
    return run


def test_the_same_implementation_compiled_and_not_compiled_are_two_columns(tmp_path, capsys):
    from omp4py_bench import cli

    python = _run_with("omp4py", "OMP4Py (py)", False, 8.0)
    native = _run_with("omp4py", "OMP4Py (C)", True, 2.0)
    assert python.backends[0].column == "omp4py"
    assert native.backends[0].column == "omp4py:C"
    results.save(tmp_path / "py.json", machine.describe(), [python])
    results.save(tmp_path / "c.json", machine.describe(), [native])
    cli.main(["report", str(tmp_path / "py.json"), str(tmp_path / "c.json")])
    printed = capsys.readouterr().out
    assert "OMP4Py (py)" in printed
    assert "OMP4Py (C)" in printed
    assert "more than one file" not in printed, "they are different columns, so nothing is ignored"
    assert printed.index("OMP4Py (py)") < printed.index("OMP4Py (C)"), "Python first, then compiled"


def test_report_says_when_an_implementation_is_in_two_files_and_keeps_the_first(tmp_path, capsys):
    from omp4py_bench import cli

    one = _run_with("omp4py", "OMP4Py (C)", True, 2.0)
    other = _run_with("omp4py", "OMP4Py (C)", True, 9.0)
    results.save(tmp_path / "one.json", machine.describe(), [one])
    results.save(tmp_path / "other.json", machine.describe(), [other])
    cli.main(["report", str(tmp_path / "one.json"), str(tmp_path / "other.json")])
    printed = capsys.readouterr().out
    assert "more than one file" in printed
    assert "2.00s" in printed
    assert "9.00s" not in printed


def test_report_prints_the_table_of_every_benchmark_and_the_summary_only_if_asked(tmp_path, capsys):
    from omp4py_bench import cli

    run = _run_with("omp4py", "OMP4Py (py)", False, 4.0)
    results.save(tmp_path / "a.json", machine.describe(), [run])
    cli.main(["report", str(tmp_path / "a.json")])
    full = capsys.readouterr().out
    assert "and speedup over one thread" in full
    assert "SUMMARY" in full
    cli.main(["report", str(tmp_path / "a.json"), "--summary"])
    only = capsys.readouterr().out
    assert "SUMMARY" in only
    assert "and speedup over one thread" not in only


def test_the_order_of_the_columns_is_sequential_python_compiled_and_pyomp():
    backends = [
        results.BackendRun("pyomp", "PyOMP"),
        results.BackendRun("omp4py_typed", "OMP4Py typed (C)", compiled=True),
        results.BackendRun("omp4py", "OMP4Py (py)"),
        results.BackendRun("seq", "sequential"),
        results.BackendRun("omp4py", "OMP4Py (C)", compiled=True),
        results.BackendRun("omp4py_typed", "OMP4Py typed (py)"),
    ]
    ordered = [b.label for b in sorted(backends, key=report.order_key)]
    assert ordered == ["sequential", "OMP4Py (py)", "OMP4Py typed (py)", "OMP4Py (C)", "OMP4Py typed (C)", "PyOMP"]


def _with_repeats(threads_and_times, key="omp4py", label="OMP4Py (py)", compiled=False):
    run = results.BenchmarkRun("pi", "Pi", "S", {"n": 10}, [n for n, _ in threads_and_times])
    measures = [results.Measure(n, list(times)) for n, times in threads_and_times]
    run.backends.append(results.BackendRun(key, label, measures=measures, compiled=compiled))
    return run


def test_the_repetitions_are_reduced_with_the_way_that_is_chosen():
    measure = results.Measure(1, [4.0, 1.0, 2.0, 5.0])
    assert measure.time("min") == 1.0
    assert measure.time("max") == 5.0
    assert measure.time("mean") == 3.0
    assert measure.time("median") == 3.0
    assert measure.time() == 1.0, "the best time by default"


def test_average_is_another_name_of_the_mean_and_an_unknown_way_is_refused():
    assert results.stat_name("average") == "mean"
    assert results.stat_name("median") == "median"
    with pytest.raises(ValueError, match="unknown way"):
        results.stat_name("mode")


def test_the_speedup_uses_the_way_that_is_chosen():
    run = _with_repeats([(1, [4.0, 8.0]), (2, [2.0, 3.0])])
    backend = run.backends[0]
    assert backend.speedup(2, "min") == 2.0  # 4 / 2
    assert backend.speedup(2, "max") == 8.0 / 3.0
    assert backend.speedup(2, "mean") == 6.0 / 2.5


def test_without_one_thread_its_time_is_calculated_from_the_fewest_threads_that_were_measured():
    run = _with_repeats([(2, [4.0]), (4, [2.0]), (8, [1.0])])
    backend = run.backends[0]
    assert backend.one_thread() == (8.0, 2)  # 2 threads x 4 s
    assert backend.speedup(8) == 8.0  # 8 s with one thread, calculated, against 1 s with 8
    measured = _with_repeats([(1, [8.0]), (2, [4.0])]).backends[0]
    assert measured.one_thread() == (8.0, None), "a measure with one thread is not calculated"


def test_the_tables_warn_that_the_time_with_one_thread_is_calculated():
    run = _with_repeats([(2, [4.0]), (4, [2.0])])
    table = report.benchmark_table(run)
    assert "there is no measure with 1 thread: it is calculated as 2 x the time with 2 threads" in table
    assert "2.00x" in table  # 8 s calculated against 4 s with 2 threads
    assert "4.00x" in table
    summary = report.summary_table([run])
    assert "has no measure with 1 thread: it is calculated as 2 x the time with 2 threads" in summary
    assert "100%" in summary  # 4x with 4 threads


def test_the_tables_do_not_warn_when_there_is_a_measure_with_one_thread():
    run = _with_repeats([(1, [4.0]), (2, [2.0])])
    assert "warning" not in report.benchmark_table(run)
    assert "warning" not in report.summary_table([run])


def test_report_chooses_how_to_treat_the_repetitions(tmp_path, capsys):
    from omp4py_bench import cli

    run = _with_repeats([(1, [1.0, 3.0, 5.0]), (2, [1.0, 2.0, 3.0])])
    results.save(tmp_path / "r.json", machine.describe(), [run])
    shown = {}
    for stat in ("min", "max", "mean", "average", "median"):
        cli.main(["report", str(tmp_path / "r.json"), "--stat", stat, "--summary"])
        shown[stat] = capsys.readouterr().out
    assert "1.00s" in shown["min"] and "best" in shown["min"]
    assert "3.00s" in shown["max"] and "worst" in shown["max"]
    assert "2.00s" in shown["mean"] and "average" in shown["mean"]
    assert shown["average"].split("SUMMARY")[1] == shown["mean"].split("SUMMARY")[1]
    assert "2.00s" in shown["median"] and "median" in shown["median"]
