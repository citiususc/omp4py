"""The tied task scheduling constraint, checked on random trees of tasks.

While a task waits (`taskwait`, `taskyield`) its thread can only start tasks that descend from it. Every task
that starts is checked against the tasks that wait in its thread. Each tree is made from a fixed seed, so the
same trees run every time (what changes is the schedule), and each one also checks that every child has finished
when its `taskwait` returns and that every task runs exactly once.
"""

import random
import threading
from time import sleep

import pytest

from test.helpers import omp_function

SOURCE = """
@omp
def spawn_kid(spec, kid_id, tree):
    with omp("task"):                       # a function of its own: each call has its own `spec` and `kid_id`
        node(spec, kid_id, tree)


@omp
def node(spec, my_id, tree):
    tree.start(my_id, spec.pause)
    kids = []
    for kid in spec.kids:
        kid_id = tree.new_id(my_id)
        kids.append(kid_id)
        spawn_kid(kid, kid_id, tree)
    if spec.yields:
        tree.wait(my_id)
        omp("taskyield")
        tree.stop_waiting()
    if spec.waits and kids:
        tree.wait(my_id)
        omp("taskwait")
        tree.stop_waiting()
        tree.check_finished(my_id, kids)
    tree.finish(my_id)


def f(spec, tree):
    with omp("parallel num_threads($threads)"):
        with omp("single"):
            node(spec, 0, tree)
"""


class Spec:
    """A task: how long it works, the tasks that it creates and whether it waits (`taskwait`, `taskyield`)."""

    def __init__(self, rng: random.Random, depth: int) -> None:
        self.pause = rng.random() < 0.1
        self.waits = rng.random() < 0.8
        self.yields = rng.random() < 0.3
        self.kids = [Spec(rng, depth - 1) for _ in range(rng.randint(1, 3))] if depth > 0 and rng.random() < 0.7 else []

    def size(self) -> int:
        return 1 + sum(kid.size() for kid in self.kids)


class Tree:
    """What happened while the tree ran, and the checks."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.parent: dict[int, int] = {}
        self.started: list[int] = []
        self.finished: set[int] = set()
        self.problems: list[str] = []
        self.next_id = 1
        self.local = threading.local()

    def new_id(self, parent: int) -> int:
        with self.lock:
            number = self.next_id
            self.next_id += 1
            self.parent[number] = parent
        return number

    def descends(self, task: int, ancestor: int) -> bool:
        while task in self.parent:
            task = self.parent[task]
            if task == ancestor:
                return True
        return False

    def waiting(self) -> list[int]:
        if not hasattr(self.local, "waiting"):
            self.local.waiting = []
        return self.local.waiting

    def start(self, task: int, pause: bool) -> None:
        waiting = self.waiting()
        if waiting and not self.descends(task, waiting[-1]):
            self.problems.append(f"task {task} started in a thread where {waiting[-1]} waits")
        with self.lock:
            self.started.append(task)
        if pause:
            sleep(0.0003)

    def wait(self, task: int) -> None:
        self.waiting().append(task)

    def stop_waiting(self) -> None:
        self.waiting().pop()

    def check_finished(self, task: int, kids: list[int]) -> None:
        unfinished = [kid for kid in kids if kid not in self.finished]
        if unfinished:
            self.problems.append(f"task {task} went on with its children {unfinished} not finished")

    def finish(self, task: int) -> None:
        with self.lock:
            self.finished.add(task)


@pytest.mark.parametrize("threads", [2, 4, 8])
def test_a_waiting_thread_starts_only_descendants_and_the_children_are_finished(threads):
    """Tied-task rule: a waiting thread starts only descendants of its task, and each task runs once."""
    f = omp_function(SOURCE, threads=threads)
    for seed in range(40):
        spec = Spec(random.Random(seed), 4)
        tree = Tree()
        f(spec, tree)
        assert tree.problems == [], f"seed {seed}: {tree.problems[:3]}"
        assert sorted(tree.started) == [0, *sorted(tree.parent)], f"seed {seed}: a task did not run exactly once"
        assert len(tree.started) == spec.size(), f"seed {seed}"
