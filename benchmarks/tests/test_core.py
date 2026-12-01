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


def test_a_file_without_the_number_of_mpi_processes_is_one_process(tmp_path):
    bench = suite.get("fib")
    seq = BACKENDS["seq"]
    seq.check()
    run = run_benchmark(bench, "S", bench.parameters("S"), [1], [seq], repeats=1, verify=False, log=lambda _t: None)
    path = tmp_path / "old.json"
    results.save(path, machine.describe(), [run])
    data = json.loads(path.read_text())
    del data["runs"][0]["ranks"]  # the files that were written before it existed
    path.write_text(json.dumps(data))
    assert results.load(path)[1][0].ranks == 1
