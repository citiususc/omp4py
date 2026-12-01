"""Command line: `omp4py-bench list | info | run | report`."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import sys
from typing import Any

from omp4py_bench import suite
from omp4py_bench.core import machine, mpi, report, results
from omp4py_bench.core.backends import BACKENDS, Backend
from omp4py_bench.core.benchmark import CLASSES, Benchmark
from omp4py_bench.core.runner import run_benchmark
from omp4py_bench.core.sizing import choose_size

__all__ = ["main"]

DEFAULT_BACKENDS = ("omp4py_typed", "omp4py", "pyomp")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omp4py-bench",
        description="Benchmarks for OpenMP in Python: OMP4Py (with and without types) and PyOMP.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="list the benchmarks and their sizes")
    info = commands.add_parser("info", help="show the machine, the Python and which implementations can run here")
    info.add_argument("--cores", type=int, help="number of physical cores, if they are not detected right")
    info.add_argument(
        "--compile",
        choices=("yes", "no"),
        default="no",
        help="`yes` checks that the OMP4Py kernels can be compiled, and shows why not if they cannot (default: no)",
    )

    run = commands.add_parser("run", help="run benchmarks (all of them but the MPI ones if none is named)")
    run.add_argument("benchmarks", nargs="*", metavar="BENCHMARK", help="benchmarks to run, see `list`")
    run.add_argument(
        "--size",
        default="auto",
        help=f"size class ({', '.join(CLASSES)}) or `auto`: the biggest class that takes about --target seconds "
        "(default: auto)",
    )
    run.add_argument("--target", type=float, default=5.0, help="seconds that `--size auto` aims at (default: 5)")
    run.add_argument(
        "--threads",
        default="auto",
        help="numbers of threads, as `1,2,4,8`, or `auto`: 1, the powers of two and the cores (default: auto)",
    )
    run.add_argument("--cores", type=int, help="number of physical cores, if they are not detected right")
    run.add_argument(
        "--backends",
        default=",".join(DEFAULT_BACKENDS),
        help=f"implementations, from: {', '.join(BACKENDS)} (default: {','.join(DEFAULT_BACKENDS)}); add `seq` to "
        "time the sequential reference",
    )
    run.add_argument("--repeats", type=int, default=3, help="repetitions of each measure (default: 3)")
    run.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="BENCHMARK.PARAM=VALUE",
        help="change a parameter of a benchmark, for example --set pi.n=100000000 (repeat for several)",
    )
    run.add_argument(
        "--compile",
        choices=("yes", "no"),
        default="no",
        help="compile the OMP4Py kernels with Cython (`yes`: it stops if it cannot) or run them as Python code "
        "(`no`, the default)",
    )
    run.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="kill an implementation that takes longer than this for one benchmark (default: no limit)",
    )
    run.add_argument("--no-verify", action="store_true", help="do not compare the results with the sequential ones")
    run.add_argument("--output", metavar="FILE", help="write the results to a JSON file, to join them with `report`")
    run.add_argument("--quiet", action="store_true", help="print only the tables")

    join = commands.add_parser("report", help="join result files (for example from PyOMP and from OMP4Py) in one table")
    join.add_argument("files", nargs="+", metavar="FILE", help="files written by `run --output`")
    join.add_argument("--threads", type=int, help="number of threads of the summary table (default: the largest)")
    join.add_argument("--summary", action="store_true", help="print only the summary, not the table of every benchmark")
    join.add_argument(
        "--stat",
        default="min",
        choices=("min", "max", "mean", "average", "median"),
        help="how the repetitions of a measure are reduced to one time: the shortest (`min`, the default), the longest, "
        "the mean (`average`) or the median",
    )
    return parser


def _value(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _overrides(items: list[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for item in items:
        try:
            target, value = item.split("=", 1)
            name, param = target.split(".", 1)
        except ValueError:
            msg = f"--set needs BENCHMARK.PARAM=VALUE, not {item!r}"
            raise SystemExit(msg) from None
        found.setdefault(name, {})[param] = _value(value)
    return found


def _list() -> None:
    for name in suite.names():
        bench = suite.get(name)
        print(f"{bench.name:<12}{bench.title}")
        print(f"{'':<12}{bench.description}")
        for size, params in bench.classes.items():
            print(f"{'':<12}class {size}: " + ", ".join(f"{k}={v:,}" if isinstance(v, int) else f"{k}={v}"
                                                      for k, v in params.items()))
        for backend, reason in bench.unsupported.items():
            print(f"{'':<12}not supported by {backend}: {reason}")
        print()
    for name, reason in suite.skipped().items():
        print(f"{name:<12}skipped: {reason}\n")


def _backends(keys: str, compile_mode: str) -> list[Backend]:
    chosen = []
    for key in (k.strip() for k in keys.split(",") if k.strip()):
        if key not in BACKENDS:
            msg = f"unknown implementation {key!r} (implementations: {', '.join(BACKENDS)})"
            raise SystemExit(msg)
        backend = BACKENDS[key]
        backend.check(compile_mode)
        chosen.append(backend)
    return chosen


def _info(args: argparse.Namespace) -> None:
    info = machine.describe(args.cores)
    print(report.machine_header(info, machine.thread_counts(info["physical_cores"])))
    for backend in _backends(",".join(BACKENDS), args.compile):
        state = "yes" if not backend.reason else f"no: {backend.reason}"
        print(f"  {backend.display():<18}{state}" + (f"   ({backend.note})" if backend.note else ""))


def _run(args: argparse.Namespace) -> None:
    log = (lambda _text: None) if args.quiet else print
    info = machine.describe(args.cores)
    physical = info["physical_cores"]
    threads = machine.thread_counts(physical) if args.threads == "auto" else sorted({int(n) for n in args.threads.split(",")})
    backends = _backends(args.backends, args.compile)
    names = args.benchmarks or [n for n in suite.names() if not suite.get(n).in_process]  # the MPI ones are named
    root = True
    if any(suite.get(name).in_process for name in names if name in suite.names()) and mpi.available():
        root = mpi.is_root()
        if not root:  # the processes of an MPI program run the same command, and only the rank 0 prints and saves
            sys.stdout = open(os.devnull, "w")  # noqa: PTH123, SIM115
    for name, reason in suite.skipped().items():
        print(f"{name}: skipped, {reason}")
    overrides = _overrides(args.overrides)
    for name in overrides:
        if name not in suite.names():
            raise SystemExit(f"--set: there is no benchmark {name!r}")
    print(report.machine_header(info, threads))
    for backend in backends:
        state = "ready" if not backend.reason else f"not available ({backend.reason})"
        print(f"  {backend.display():<18}{state}" + (f"   note: {backend.note}" if backend.note else ""))
    if not any(b.parallel and not b.reason for b in backends):
        print("\nNo parallel implementation can run in this Python: only the sequential reference is available.")

    runs: list[results.BenchmarkRun] = []
    for name in names:
        bench = suite.get(name)
        missing = [m for m in bench.requires if importlib.util.find_spec(m) is None]
        if missing:
            print(f"\n{bench.title} [{name}]: skipped, it needs {', '.join(missing)} (the `mpi` extra)")
            continue
        runs.append(_run_one(bench, args, backends, threads, overrides.get(name, {}), log))

    print(report.summary_table(runs))
    if args.output and root:
        results.save(args.output, info, runs)
        print(f"\nresults written to {args.output}")


def _run_one(
    bench: Benchmark,
    args: argparse.Namespace,
    backends: list[Backend],
    threads: list[int],
    overrides: dict[str, Any],
    log: Any,
) -> results.BenchmarkRun:
    size = args.size.upper() if args.size != "auto" else "auto"
    if size == "auto":
        size = choose_size(bench, backends, max(threads), args.target, args.compile, log)
        if bench.in_process:  # every process measured by itself: they have to use the same size
            size = mpi.broadcast(size)
    params = bench.parameters(size, overrides)
    ranks = mpi.rank_and_size()[1] if bench.in_process else 1
    print(report.benchmark_header(bench, size + (" (auto)" if args.size == "auto" else ""), params, ranks))
    run = run_benchmark(
        bench, size, params, threads, backends, args.repeats, not args.no_verify, args.compile, args.timeout, log,
    )
    run.ranks = ranks
    print(report.benchmark_table(run))
    return run


def _report(args: argparse.Namespace) -> None:
    stat = results.stat_name(args.stat)
    merged: dict[tuple[str, str, int], results.BenchmarkRun] = {}
    for path in args.files:
        info, runs = results.load(path)
        print(f"{path}: Python {info['python']} (GIL {'on' if info['gil'] else 'off'}), "
              f"{info['physical_cores']} cores, {info['system']}")
        for run in runs:
            target = merged.setdefault((run.name, run.size, run.ranks), run)
            if target is run:
                continue
            if target.params != run.params:
                print(f"  warning: {run.name} class {run.size} has different parameters in {path}")
            for backend in run.backends:
                known = target.backend(backend.column)
                if known is not None and known.status == "ok" and backend.status == "ok":
                    print(f"  warning: {run.name} class {run.size}: {backend.label} is in more than one file, "
                          f"the first one is kept ({path} is ignored for it)")
                if known is None or (known.status != "ok" and backend.status == "ok"):
                    if known is not None:
                        target.backends.remove(known)
                    target.backends.append(backend)
            target.threads = sorted({*target.threads, *run.threads})
    for run in merged.values():
        run.backends.sort(key=report.order_key)
        if not args.summary:
            print(report.run_header(run))
            print(report.benchmark_table(run, stat))
    print(report.summary_table(list(merged.values()), args.threads, stat))


def main(argv: list[str] | None = None) -> None:
    """Run the command line.

    Args:
        argv: Arguments. By default the ones of the process.
    """
    args = _parser().parse_args(argv)
    if args.command == "list":
        _list()
    elif args.command == "info":
        _info(args)
    elif args.command == "run":
        _run(args)
    else:
        _report(args)
    sys.stdout.flush()
