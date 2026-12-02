"""Every benchmark of the suite, looked at without OMP4Py or PyOMP: its description, its sizes and its sequential run.

The sequential implementation defines the right result, so `check` has to accept it for the smallest size. These tests
are the ones that a new benchmark has to pass before it is run with the other implementations.
"""


import pytest

from omp4py_bench import suite
from omp4py_bench.core.backends import BACKENDS
from omp4py_bench.core.benchmark import CLASSES
from omp4py_bench.core.worker import normalize

NAMES = suite.names()


def test_there_are_benchmarks():
    assert {"pi", "pi-dynamic", "mandelbrot", "collatz", "fib"} <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_the_classes_have_the_same_parameters_and_grow(name):
    bench = suite.get(name)
    assert list(bench.classes) == [size for size in CLASSES if size in bench.classes]
    assert "S" in bench.classes
    keys = {frozenset(params) for params in bench.classes.values()}
    assert len(keys) == 1, "every class needs the same parameters"
    works = [bench.work(bench.classes[size]) for size in bench.classes]
    assert all(a < b for a, b in zip(works, works[1:])), "each class has to be more work than the one before"
    assert all(5 <= b / a <= 12 for a, b in zip(works, works[1:])), "each class has about eight times the work"
    assert set(bench.meanings) >= set(bench.classes["S"]), "every parameter needs a meaning"


@pytest.mark.parametrize("name", NAMES)
def test_the_implementations_exist_for_what_is_supported(name):
    bench = suite.get(name)
    folder = suite.__path__[0] + "/" + bench.module
    import os

    for key in BACKENDS:
        exists = os.path.exists(f"{folder}/impl_{key}.py")
        if key in bench.unsupported:
            assert bench.unsupported[key], "an unsupported backend needs the reason"
            if not bench.package:  # benchmarks that share the code (static and dynamic) share the files too
                assert not exists, f"impl_{key}.py exists but {key} is declared unsupported"
        else:
            assert exists, f"{name} has no impl_{key}.py and does not say why"
    assert os.path.exists(f"{folder}/impl_seq.py")


@pytest.mark.parametrize("name", NAMES)
def test_the_sequential_implementation_gives_a_result_that_the_benchmark_accepts(name):
    bench = suite.get(name)
    from omp4py_bench.core.backends import load_module

    module = load_module(bench.module, "seq")
    params = bench.parameters("S")
    inputs = bench.make_inputs(params)
    state = module.prepare(inputs) if hasattr(module, "prepare") else inputs
    result = module.run(state)
    assert bench.check(result, params) is None
    summary = bench.summarize(result)
    assert bench.same(summary, normalize(summary)), "a summary has to be the same after going through JSON"
    assert bench.show(result)


@pytest.mark.parametrize("name", NAMES)
def test_the_inputs_are_the_same_every_time(name):
    bench = suite.get(name)
    from omp4py_bench.core.backends import load_module

    module = load_module(bench.module, "seq")
    params = bench.parameters("S")
    results = []
    for _ in range(2):
        inputs = bench.make_inputs(params)
        state = module.prepare(inputs) if hasattr(module, "prepare") else inputs
        results.append(bench.summarize(module.run(state)))
    assert bench.same(results[0], results[1])


def test_the_parameters_can_be_changed_and_a_wrong_one_is_refused():
    bench = suite.get("pi")
    assert bench.parameters("S", {"n": 10})["n"] == 10
    with pytest.raises(KeyError, match="no parameter"):
        bench.parameters("S", {"nn": 10})
    with pytest.raises(KeyError, match="no class"):
        bench.parameters("Z")


def test_an_unknown_benchmark_is_refused():
    with pytest.raises(KeyError, match="no benchmark"):
        suite.get("nothing")


def test_the_benchmarks_that_need_a_lot_of_memory_can_be_left_out():
    from omp4py_bench import cli

    everything = cli._default_names(skip_memory=False)
    lean = cli._default_names(skip_memory=True)
    heavy = {name for name in everything if suite.get(name).memory}
    assert {"qsort", "maze", "graphc", "wordcount"} <= heavy
    assert set(lean) == set(everything) - heavy
    assert "jacobi-mpi" not in everything, "the MPI benchmarks are only run when they are named"
