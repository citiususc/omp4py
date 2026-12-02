"""The machinery of the suite: threads, sizes, the runner in its own process, the reports and the files of results."""

import json
import os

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
    run, first = run_backend(bench, BACKENDS["seq"], bench.parameters("S"), [1], 1, False, False, log=lambda _t: None)
    assert run.status == "ok"
    assert [m.threads for m in run.measures] == [1]
    assert first == pytest.approx(3.14159265, abs=1e-6)
    assert run.measures[0].error is None


def test_an_unsupported_implementation_is_not_started():
    bench = suite.get("pi-dynamic")
    run, first = run_backend(bench, BACKENDS["pyomp"], bench.parameters("S"), [1], 1, True, False)
    assert run.status == "unsupported"
    assert "static" in run.reason
    assert first is None


def test_a_crash_is_a_failure_of_that_implementation_and_not_of_the_run(monkeypatch):
    bench = suite.get("pi")
    monkeypatch.setattr("omp4py_bench.core.runner.sys.executable", __import__("sys").executable)
    run, first = run_backend(bench, BACKENDS["seq"], {"n": "not a number", "schedule": "static", "chunk": 1}, [1], 1, False, False, log=lambda _t: None)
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
    assert choose_size(bench, [seq], 1, 0.0001, False, log=lambda _t: None) == "S"  # nothing fits: the smallest one
    chosen = choose_size(bench, [seq], 1, 10_000.0, False, log=lambda _t: None)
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
    assert runs[0].backend("seq").measures[0].time() == run.backend("seq").measures[0].time()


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


def _run_with(backend_key, label, mode, seconds, times=None):
    """A benchmark `pi` where an implementation took `seconds` with one thread and half with two."""
    run = results.BenchmarkRun("pi", "Pi", "S", {"n": 10}, [1, 2])
    measures = [results.Measure(1, times or [seconds]), results.Measure(2, [seconds / 2])]
    run.backends.append(results.BackendRun(backend_key, label, measures=measures, mode=mode))
    return run


def _save(path, *runs):
    results.save(path, machine.describe(), list(runs))
    return str(path)


def test_the_same_implementation_in_two_modes_is_two_columns(tmp_path, capsys):
    pure = _run_with("omp4py", "OMP4Py", "pure", 8.0)
    hybrid = _run_with("omp4py", "OMP4Py", "hybrid", 2.0)
    assert pure.backends[0].column == "omp4py:pure"
    assert hybrid.backends[0].column == "omp4py:hybrid"
    cli.main(["report", _save(tmp_path / "pure.json", pure), _save(tmp_path / "hybrid.json", hybrid)])
    printed = capsys.readouterr().out
    assert "pure" in printed and "hybrid" in printed
    assert "more than one file" not in printed, "they are different columns, so nothing is ignored"
    assert printed.index("pure") < printed.index("hybrid"), "pure first, then hybrid"


def test_report_says_when_an_implementation_is_in_two_files_and_keeps_the_first(tmp_path, capsys):
    one = _run_with("omp4py", "OMP4Py", "compiled", 2.0)
    other = _run_with("omp4py", "OMP4Py", "compiled", 9.0)
    cli.main(["report", _save(tmp_path / "one.json", one), _save(tmp_path / "other.json", other)])
    printed = capsys.readouterr().out
    assert "more than one file" in printed
    assert "2.00s" in printed
    assert "9.00s" not in printed


def test_report_chooses_the_sections_that_it_prints(tmp_path, capsys):
    path = _save(tmp_path / "a.json", _run_with("omp4py", "OMP4Py", "pure", 4.0))
    cli.main(["report", path])
    full = capsys.readouterr().out
    assert "and speedup over one thread" in full
    assert "SUMMARY" in full
    assert "SCALABILITY" in full
    cli.main(["report", path, "--sections", "summary"])
    only = capsys.readouterr().out
    assert "SUMMARY" in only
    assert "and speedup over one thread" not in only
    assert "SCALABILITY" not in only
    with pytest.raises(SystemExit):
        cli.main(["report", path, "--sections", "nothing"])


def test_the_order_of_the_columns_is_sequential_then_by_mode_and_pyomp_last():
    backends = [
        results.BackendRun("pyomp", "PyOMP", mode="jit"),
        results.BackendRun("omp4py_typed", "OMP4Py typed", mode="compiled"),
        results.BackendRun("omp4py", "OMP4Py", mode="pure"),
        results.BackendRun("seq", "sequential"),
        results.BackendRun("omp4py", "OMP4Py", mode="compiled"),
        results.BackendRun("omp4py_typed", "OMP4Py typed", mode="hybrid"),
    ]
    ordered = [(b.backend, b.mode) for b in sorted(backends, key=report.order_key)]
    assert ordered == [
        ("seq", "python"),
        ("omp4py", "pure"),
        ("omp4py_typed", "hybrid"),
        ("omp4py", "compiled"),
        ("omp4py_typed", "compiled"),
        ("pyomp", "jit"),
    ]


def _with_repeats(threads_and_times, key="omp4py", label="OMP4Py", mode="pure"):
    run = results.BenchmarkRun("pi", "Pi", "S", {"n": 10}, [n for n, _ in threads_and_times])
    measures = [results.Measure(n, list(times)) for n, times in threads_and_times]
    run.backends.append(results.BackendRun(key, label, measures=measures, mode=mode))
    return run


def test_the_repetitions_are_reduced_with_the_way_that_is_chosen():
    measure = results.Measure(1, [4.0, 1.0, 2.0, 5.0])
    assert measure.time("min") == 1.0
    assert measure.time("max") == 5.0
    assert measure.time("mean") == 3.0
    assert measure.time("median") == 3.0
    assert measure.time() == 1.0, "the best time by default"
    assert measure.spread == 4.0, "the longest is 400 % over the shortest"


def test_average_is_another_name_of_the_mean_and_an_unknown_way_is_refused():
    assert results.stat_name("average") == "mean"
    assert results.stat_name("median") == "median"
    with pytest.raises(ValueError, match="unknown way"):
        results.stat_name("mode")


def test_the_speedup_uses_the_way_that_is_chosen():
    backend = _with_repeats([(1, [4.0, 8.0]), (2, [2.0, 3.0])]).backends[0]
    assert backend.speedup(2, "min") == 2.0  # 4 / 2
    assert backend.speedup(2, "max") == 8.0 / 3.0
    assert backend.speedup(2, "mean") == 6.0 / 2.5


def test_without_one_thread_its_time_is_calculated_from_the_fewest_threads_that_were_measured():
    backend = _with_repeats([(2, [4.0]), (4, [2.0]), (8, [1.0])]).backends[0]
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
    scalability = report.scalability_table([run])
    assert "there is no measure with 1 thread: it is calculated as 2 x the time with 2 threads" in scalability
    assert "100%" in scalability  # 4x with 4 threads


def test_the_tables_do_not_warn_when_there_is_a_measure_with_one_thread():
    run = _with_repeats([(1, [4.0]), (2, [2.0])])
    assert "warning" not in report.benchmark_table(run)
    assert "warning" not in report.scalability_table([run])


def test_report_chooses_how_to_treat_the_repetitions(tmp_path, capsys):
    path = _save(tmp_path / "r.json", _with_repeats([(1, [1.0, 3.0, 5.0]), (2, [1.0, 2.0, 3.0])]))
    shown = {}
    for stat in ("min", "max", "mean", "average", "median"):
        cli.main(["report", path, "--stat", stat, "--sections", "summary"])
        shown[stat] = capsys.readouterr().out
    assert "1.00s" in shown["min"] and "best" in shown["min"]
    assert "3.00s" in shown["max"] and "worst" in shown["max"]
    assert "2.00s" in shown["mean"] and "average" in shown["mean"]
    assert shown["average"].split("SUMMARY")[1] == shown["mean"].split("SUMMARY")[1]
    assert "2.00s" in shown["median"] and "median" in shown["median"]


def _modes():
    """The same benchmark with OMP4Py in every mode, with and without types, the sequential code and PyOMP."""
    times = {
        ("seq", "python"): 64.0,
        ("omp4py", "pure"): 80.0,
        ("omp4py", "hybrid"): 40.0,
        ("omp4py", "compiled"): 10.0,
        ("omp4py_typed", "compiled"): 1.0,
        ("pyomp", "jit"): 2.0,
    }
    run = results.BenchmarkRun("pi", "Pi", "S", {"n": 10}, [1, 2])
    for (key, mode), one in times.items():
        threads = [1] if key == "seq" else [1, 2]
        measures = [results.Measure(n, [one / n]) for n in threads]
        run.backends.append(results.BackendRun(key, key, measures=measures, mode=mode))
    return run


def test_the_gains_say_what_each_change_gives():
    table = report.gains_table([_modes()])
    assert "native runtime" in table
    assert "2.00x" in table  # pure against hybrid: 80 s / 40 s
    assert "everything" in table
    assert "80.00x" in table  # pure against typed and compiled: 80 s / 1 s
    assert "types" in table.split("everything")[0], "the types are measured compiled"
    assert "types (" not in table, "the types are only compared in compiled mode"


def test_there_are_no_gains_when_only_one_mode_was_measured():
    assert report.gains_table([_with_repeats([(1, [4.0]), (2, [2.0])])]) == ""


def test_the_summary_compares_with_the_sequential_code_and_with_pyomp():
    table = report.summary_table([_modes()])
    assert "vs sequential" in table and "vs PyOMP" in table
    for mode in ("pure", "hybrid", "compiled", "jit"):
        assert mode in table


def test_the_scalability_has_the_speedup_and_the_efficiency_of_every_column():
    table = report.scalability_table([_modes()])
    assert "2.00x" in table and "100%" in table, "the times are exactly halved by the second thread"
    assert "seq" not in table, "the sequential code is not parallel"


def test_the_scalability_says_how_stable_the_measures_are():
    quiet = _with_repeats([(1, [4.0, 4.2]), (2, [2.0, 2.1])])
    assert "stability" in report.scalability_table([quiet])
    assert "noisy" not in report.scalability_table([quiet])
    noisy = _with_repeats([(1, [4.0, 8.0]), (2, [2.0, 2.1])])
    assert "noisy" in report.scalability_table([noisy])


def test_pure_chooses_the_python_runtime_for_the_processes_of_the_benchmarks(monkeypatch):
    monkeypatch.delenv("OMP4PY_PURE", raising=False)
    cli.main(["info", "--pure"])
    assert os.environ["OMP4PY_PURE"] == "1"
    monkeypatch.delenv("OMP4PY_PURE")


def test_compiling_with_the_pure_runtime_is_refused():
    if machine.omp4py_runtime() != "pure":
        pytest.skip("this process uses the native runtime")
    omp4py = BACKENDS["omp4py"]
    assert not omp4py.check(compiled=True)
    assert "native runtime" in omp4py.reason


def test_pure_and_compile_cannot_be_given_together(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "pi", "--pure", "--compile"])
    assert "not allowed with argument" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["info", "--pure", "--compile"])


def test_the_typed_implementation_is_only_measured_when_compiled(capsys):
    typed = BACKENDS["omp4py_typed"]
    assert typed.compiled_only
    assert not BACKENDS["omp4py"].compiled_only
    assert cli._backends("omp4py_typed,seq", compiled=False, skip=True) == [BACKENDS["seq"]]
    assert "only matter when the code is compiled" in capsys.readouterr().out
    assert typed in cli._backends("omp4py_typed", compiled=False), "`info` lists it anyway"


def test_report_refuses_files_from_different_machines(tmp_path):
    one = _save(tmp_path / "one.json", _run_with("omp4py", "OMP4Py", "pure", 4.0))
    other = tmp_path / "other.json"
    results.save(other, {**machine.describe(), "physical_cores": 999}, [_run_with("omp4py", "OMP4Py", "hybrid", 2.0)])
    with pytest.raises(SystemExit, match="not measured on the same machine"):
        cli.main(["report", one, str(other)])


def test_report_accepts_files_with_another_python_or_packages(tmp_path, capsys):
    one = _save(tmp_path / "one.json", _run_with("omp4py", "OMP4Py", "pure", 4.0))
    other = tmp_path / "other.json"
    different_python = {**machine.describe(), "python": "3.12.0", "gil": True, "packages": {}}
    results.save(other, different_python, [_run_with("pyomp", "PyOMP", "jit", 2.0)])
    cli.main(["report", one, str(other)])
    assert "PyOMP" in capsys.readouterr().out


def test_report_refuses_files_with_other_parameters(tmp_path):
    one = _run_with("omp4py", "OMP4Py", "pure", 4.0)
    other = _run_with("omp4py", "OMP4Py", "hybrid", 2.0)
    other.params = {"n": 20}
    with pytest.raises(SystemExit, match="other parameters"):
        cli.main(["report", _save(tmp_path / "one.json", one), _save(tmp_path / "other.json", other)])


def test_report_says_what_every_file_was_measured_with(tmp_path, capsys):
    pure = _save(tmp_path / "pure.json", _run_with("omp4py", "OMP4Py", "pure", 4.0))
    other = tmp_path / "pyomp.json"
    results.save(other, {**machine.describe(), "python": "3.12.0", "gil": True, "omp4py_runtime": None},
                 [_run_with("pyomp", "PyOMP", "jit", 2.0)])
    cli.main(["report", pure, str(other), "--sections", "environments"])
    printed = capsys.readouterr().out
    assert "ENVIRONMENTS" in printed
    lines = {line.split()[0]: line for line in printed.splitlines() if line.startswith(("pure.json", "pyomp.json"))}
    assert "OMP4Py [pure]" in lines["pure.json"]
    assert "3.12.0" in lines["pyomp.json"] and "on" in lines["pyomp.json"] and "PyOMP [jit]" in lines["pyomp.json"]
    cli.main(["report", pure, "--sections", "summary"])
    assert "ENVIRONMENTS" not in capsys.readouterr().out


def test_a_parameter_that_defines_the_benchmark_cannot_be_changed():
    pi = suite.get("pi")
    assert pi.parameters("S", {"n": 5})["n"] == 5
    with pytest.raises(KeyError, match="cannot change 'schedule'"):
        pi.parameters("S", {"schedule": "dynamic"})
    with pytest.raises(KeyError, match="cannot change 'chunk'"):
        pi.parameters("S", {"chunk": 8})
    assert suite.get("pi-dynamic").parameters("S", {"chunk": 8})["chunk"] == 8, "it matters with a dynamic schedule"
    with pytest.raises(KeyError, match="cannot change 'schedule'"):
        suite.get("pi-dynamic").parameters("S", {"schedule": "static"})


def test_set_stops_before_running_when_a_parameter_cannot_be_changed():
    with pytest.raises(SystemExit, match="cannot change 'schedule'"):
        cli.main(["run", "pi", "--set", "pi.schedule=dynamic"])
    with pytest.raises(SystemExit, match="no parameter 'nothing'"):
        cli.main(["run", "pi", "--set", "pi.nothing=1"])


def test_list_says_what_cannot_be_changed(capsys):
    cli.main(["list"])
    assert "schedule cannot be changed" in capsys.readouterr().out
