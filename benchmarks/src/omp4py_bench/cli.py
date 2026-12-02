"""Command line: `omp4py-bench list | info | run | report`."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from omp4py_bench import suite
from omp4py_bench.core import machine, mpi, report, results
from omp4py_bench.core.backends import BACKENDS, Backend
from omp4py_bench.core.benchmark import CLASSES, Benchmark
from omp4py_bench.core.runner import run_benchmark
from omp4py_bench.core.sizing import choose_size

__all__ = ["main"]

DEFAULT_BACKENDS = ("omp4py_typed", "omp4py", "pyomp")


def _mode_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that choose the mode of OMP4Py: they exclude each other."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--pure",
        action="store_true",
        help="`pure` mode: the OMP4Py runtime written in Python (the same as OMP4PY_PURE=1) instead of the native one",
    )
    group.add_argument(
        "--compile",
        action="store_true",
        help="`compiled` mode: compile the OMP4Py kernels with Cython (it stops if it cannot) and measure the typed "
        "implementation too. Without --pure or --compile OMP4Py runs in `hybrid` mode (or `pure` if the native runtime "
        "is not built)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omp4py-bench",
        description="Benchmarks for OpenMP in Python: OMP4Py (with and without types) and PyOMP.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="list the benchmarks and their sizes")
    info = commands.add_parser("info", help="show the machine, the Python and which implementations can run here")
    info.add_argument("--cores", type=int, help="number of physical cores, if they are not detected right")
    _mode_options(info)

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
    _mode_options(run)
    run.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="kill an implementation that takes longer than this for one benchmark (default: no limit)",
    )
    run.add_argument(
        "--skip-memory",
        action="store_true",
        help="when no benchmark is named, leave out the ones whose memory grows a lot with the class (`list` says which)",
    )
    run.add_argument("--no-verify", action="store_true", help="do not compare the results with the sequential ones")
    run.add_argument("--output", metavar="FILE", help="write the results to a JSON file, to join them with `report`")
    run.add_argument("--quiet", action="store_true", help="print only the tables")

    join = commands.add_parser("report", help="join result files (for example from PyOMP and from OMP4Py) in one table")
    join.add_argument("files", nargs="+", metavar="FILE", help="files written by `run --output`")
    join.add_argument("--threads", type=int, help="number of threads of the summary table (default: the largest)")
    join.add_argument(
        "--sections",
        default=",".join(report.SECTIONS),
        help=f"what to print, from: {', '.join(report.SECTIONS)} (default: all). `tables` is the table of every benchmark, "
        "`environments` the Python and the libraries of every file, `summary` the times of all of them, `gains` what the runtime, the compilation and the types give, and "
        "`scalability` the speedup with each number of threads",
    )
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
        if bench.memory:
            print(f"{'':<12}its memory grows a lot with the class (`run --skip-memory` leaves it out)")
        for param, reason in bench.fixed.items():
            print(f"{'':<12}{param} cannot be changed: {reason}")
        for backend, reason in bench.unsupported.items():
            print(f"{'':<12}not supported by {backend}: {reason}")
        print()
    for name, reason in suite.skipped().items():
        print(f"{name:<12}skipped: {reason}\n")


def _sections(text: str) -> list[str]:
    chosen = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in report.SECTIONS]
    if unknown:
        msg = f"unknown section {unknown[0]!r} (sections: {', '.join(report.SECTIONS)})"
        raise SystemExit(msg)
    return chosen


def _default_names(skip_memory: bool) -> list[str]:  # noqa: FBT001
    """Give the benchmarks that `run` runs when none is named: all but the MPI ones (they are named), and the ones that
    need a lot of memory if `skip_memory`."""
    benchmarks = [suite.get(name) for name in suite.names()]
    return [b.name for b in benchmarks if not b.in_process and not (skip_memory and b.memory)]


def _backends(keys: str, compiled: bool, skip: bool = False) -> list[Backend]:  # noqa: FBT001, FBT002
    """Check the implementations that were asked for.

    Args:
        keys: Their keys, separated by commas.
        compiled: Whether the OMP4Py kernels are compiled (`--compile`).
        skip: Leave out (and say it) the ones that are only measured compiled, if they are not.
    """
    chosen = []
    for key in (k.strip() for k in keys.split(",") if k.strip()):
        if key not in BACKENDS:
            msg = f"unknown implementation {key!r} (implementations: {', '.join(BACKENDS)})"
            raise SystemExit(msg)
        backend = BACKENDS[key]
        if skip and backend.compiled_only and not compiled:
            print(f"{backend.label}: not measured, the types only matter when the code is compiled (use --compile)")
            continue
        backend.check(compiled)
        chosen.append(backend)
    return chosen


def _info(args: argparse.Namespace) -> None:
    info = machine.describe(args.cores)
    print(report.machine_header(info, machine.thread_counts(info["physical_cores"])))
    for backend in _backends(",".join(BACKENDS), args.compile):
        state = "yes" if not backend.reason else f"no: {backend.reason}"
        print(f"  {backend.display():<26}{state}" + (f"   ({backend.note})" if backend.note else ""))


def _run(args: argparse.Namespace) -> None:
    log = (lambda _text: None) if args.quiet else print
    info = machine.describe(args.cores)
    physical = info["physical_cores"]
    threads = machine.thread_counts(physical) if args.threads == "auto" else sorted({int(n) for n in args.threads.split(",")})
    backends = _backends(args.backends, args.compile, skip=True)
    names = args.benchmarks or _default_names(args.skip_memory)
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
        try:
            suite.get(name).parameters("S", overrides[name])
        except KeyError as error:
            raise SystemExit(f"--set: {error.args[0]}") from None
    print(report.machine_header(info, threads))
    for backend in backends:
        state = "ready" if not backend.reason else f"not available ({backend.reason})"
        print(f"  {backend.display():<26}{state}" + (f"   note: {backend.note}" if backend.note else ""))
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

    print(report.report(runs, stat="min"))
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


SAME_MACHINE = ("system", "machine", "processor", "physical_cores", "logical_cores")
"""What has to be equal in the files that `report` joins (the Python and the packages may differ: PyOMP and OMP4Py
usually run in different environments)."""


def _report(args: argparse.Namespace) -> None:
    stat = results.stat_name(args.stat)
    sections = _sections(args.sections)
    merged: dict[tuple[str, str, int], results.BenchmarkRun] = {}
    first: tuple[str, dict[str, Any]] | None = None
    loaded: list[tuple[str, dict[str, Any], list[str]]] = []
    for path in args.files:
        info, runs = results.load(path)
        if first is None:
            first = path, info
        for key in SAME_MACHINE:
            if info[key] != first[1][key]:
                msg = (
                    f"report: {path} was not measured on the same machine as {first[0]} ({key}: "
                    f"{info[key]!r} and {first[1][key]!r}): the times cannot be compared"
                )
                raise SystemExit(msg)
        loaded.append((Path(path).name, info, report.measured(runs)))
        for run in runs:
            target = merged.setdefault((run.name, run.size, run.ranks), run)
            if target is run:
                continue
            if target.params != run.params:
                msg = (
                    f"report: {run.name} class {run.size} has other parameters in {path} than in the first file that "
                    f"has it ({run.params} and {target.params}): the times cannot be compared (use the same --size and "
                    "--set in every run)"
                )
                raise SystemExit(msg)
            for backend in run.backends:
                known = target.backend(backend.backend, backend.mode)
                if known is not None and known.status == "ok" and backend.status == "ok" and backend.backend != "seq":  # every file has it
                    print(f"  warning: {run.name} class {run.size}: {backend.label} ({backend.mode}) is in more than one file, "
                          f"the first one is kept ({path} is ignored for it)")
                if known is None or (known.status != "ok" and backend.status == "ok"):
                    if known is not None:
                        target.backends.remove(known)
                    target.backends.append(backend)
            target.threads = sorted({*target.threads, *run.threads})
    if first is not None:
        info = first[1]
        print(f"{info['system']} ({info['machine']}), {info['physical_cores']} cores, {info['logical_cores']} logical")
    if "environments" in sections:
        print(report.environments_table(loaded))
    for run in merged.values():
        run.backends.sort(key=report.order_key)
        if "tables" in sections:
            print(report.run_header(run))
            print(report.benchmark_table(run, stat))
    print(report.report(list(merged.values()), sections, args.threads, stat))


def main(argv: list[str] | None = None) -> None:
    """Run the command line.

    Args:
        argv: Arguments. By default the ones of the process.
    """
    args = _parser().parse_args(argv)
    if getattr(args, "pure", False):
        os.environ["OMP4PY_PURE"] = "1"  # before OMP4Py is imported: the processes of the benchmarks inherit it
    if args.command == "list":
        _list()
    elif args.command == "info":
        _info(args)
    elif args.command == "run":
        _run(args)
    else:
        _report(args)
    sys.stdout.flush()
