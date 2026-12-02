"""The `task` construct: creation of explicit tasks, where and when they run, and its clauses.

A task is executed once, by some thread of the team, at the latest when the team reaches a barrier (an explicit
one or the implicit one at the end of the region). The `if` clause with a false expression makes the task
undeferred, and `final` makes the task and all its descendants included: in both cases the thread that creates
the task executes it at once. A task created outside a parallel region is executed at once too.
"""

import pytest

from test.helpers import omp_function

TEAM_SIZES = [1, 2, 4]

# ---- creation and execution --------------------------------------------------------------------------------------

COUNT = """
@omp
def create(i, counts):
    with omp("task"):
        with omp("critical"):
            counts[i] += 1


def f(n, counts):
    with omp("parallel num_threads($threads)"):
        with omp("single"):
            for i in range(n):
                create(i, counts)
"""


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_every_task_is_executed_exactly_once(threads):
    """The tasks are not waited for explicitly: the barrier at the end of the region finishes them."""
    f = omp_function(COUNT, threads=threads)
    counts = [0] * 200
    f(len(counts), counts)
    assert counts == [1] * 200


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_the_tasks_of_a_team_are_finished_at_a_barrier(threads):
    """After the barrier every thread sees all the tasks done, although nobody has called `taskwait`."""
    f = omp_function(
        """
        @omp
        def create(done):
            with omp("task"):
                with omp("critical"):
                    done.append(1)


        def f(n, seen):
            done = []
            with omp("parallel num_threads($threads)"):
                with omp("single nowait"):
                    for _ in range(n):
                        create(done)
                omp("barrier")
                seen.append(len(done))
        """,
        threads=threads,
    )
    seen = []
    f(50, seen)
    assert seen == [50] * threads


@pytest.mark.parametrize("threads", [2, 4])
def test_every_thread_can_create_tasks(threads):
    """Every thread of the team can create tasks, and all of them are executed exactly once."""
    f = omp_function(
        """
        @omp
        def create(count):
            with omp("task"):
                with omp("critical"):
                    count[0] += 1


        def f(count):
            with omp("parallel num_threads($threads)"):
                for _ in range(5):
                    create(count)
        """,
        threads=threads,
    )
    count = [0]
    f(count)
    assert count[0] == 5 * threads


def test_a_task_created_outside_a_parallel_region_is_executed_at_once():
    """Outside a parallel region the task is undeferred: the initial thread runs it before going on."""
    f = omp_function(
        """
        def f(out):
            with omp("task"):
                out.append(("task", omp_get_thread_num()))
            out.append("after")
        """,
    )
    out = []
    f(out)
    assert out == [("task", 0), "after"]


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_a_task_can_create_tasks(threads):
    """A full tree of tasks: each task creates two more until the depth is 0."""
    f = omp_function(
        """
        @omp
        def node(depth, count):
            with omp("critical"):
                count[0] += 1
            if depth > 0:
                with omp("task"):
                    node(depth - 1, count)
                with omp("task"):
                    node(depth - 1, count)


        def f(count):
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    node(6, count)
        """,
        threads=threads,
    )
    count = [0]
    f(count)
    assert count[0] == 2**7 - 1


def test_the_regions_one_after_another_are_independent():
    """Consecutive parallel regions with tasks do not leave state behind that alters the next region."""
    f = omp_function(COUNT, threads=3)
    for _ in range(3):
        counts = [0] * 30
        f(len(counts), counts)
        assert counts == [1] * 30


# ---- data sharing ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_the_variables_of_the_enclosing_function_are_shared(threads):
    """A task that assigns a variable of the function changes the original, and the creator reads it after the wait."""
    f = omp_function(
        """
        def f():
            result = 0
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    with omp("task"):
                        result = 42
                    omp("taskwait")
            return result
        """,
        threads=threads,
    )
    assert f() == 42


@pytest.mark.parametrize("clause", ["", "shared(result)"])
def test_shared_may_be_written_in_the_clause(clause):
    """An explicit shared clause is accepted and behaves like the default, so the task writes the original."""
    f = omp_function(
        """
        def f():
            result = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    with omp("task $clause"):
                        result.append(7)
                    omp("taskwait")
            return result
        """,
        clause=clause,
    )
    assert f() == [7]


def test_a_private_variable_of_a_task_is_not_the_original():
    """A private variable is a new copy per task, so assigning it leaves the original unchanged."""
    f = omp_function(
        """
        def f():
            x = 5
            inside = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    with omp("task private(x)"):
                        x = 7
                        inside.append(x)
                    omp("taskwait")
            return x, inside
        """,
    )
    assert f() == (5, [7])


def test_a_firstprivate_variable_starts_with_the_value_of_the_original():
    """A firstprivate variable is initialised from the original; writes to it do not reach the original."""
    f = omp_function(
        """
        def f():
            x = 5
            inside = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    with omp("task firstprivate(x)"):
                        inside.append(x)
                        x = 7
                    omp("taskwait")
            return x, inside
        """,
    )
    assert f() == (5, [5])


def test_a_firstprivate_variable_is_copied_when_the_task_is_created():
    """The firstprivate copy is taken at task creation, so later changes by the creator do not show."""
    f = omp_function(
        """
        def f():
            inside = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    x = 1
                    with omp("task firstprivate(x)"):
                        inside.append(x)
                    x = 2
                    omp("taskwait")
            return inside
        """,
    )
    assert f() == [1]


def test_the_variable_of_a_loop_that_creates_tasks_is_firstprivate_in_the_task():
    """The variable of the loop changes while the tasks are created, so each task has to keep the value that it had."""
    f = omp_function(
        """
        def f():
            seen = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    for i in range(6):
                        with omp("task"):
                            with omp("critical"):
                                seen.append(i)
                    omp("taskwait")
            return sorted(seen)
        """,
    )
    assert f() == list(range(6))


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_the_variable_of_a_worksharing_loop_is_firstprivate_in_the_task(threads):
    """A variable the task only reads is firstprivate by default, so each task sees its own iteration."""
    f = omp_function(
        """
        def f(n):
            seen = []
            with omp("parallel num_threads($threads)"):
                with omp("for"):
                    for i in range(n):
                        with omp("task"):
                            with omp("critical"):
                                seen.append(i)
                omp("taskwait")
            return sorted(seen)
        """,
        threads=threads,
    )
    assert f(40) == list(range(40))


def test_a_variable_of_a_private_clause_that_the_task_reads_is_firstprivate():
    """A variable private in the enclosing region is firstprivate in a task that reads it, by default."""
    f = omp_function(
        """
        def f():
            base = 0
            seen = []
            with omp("parallel num_threads(2) firstprivate(base)"):
                with omp("single"):
                    base = 10
                    with omp("task"):
                        seen.append(base)
                    base = 20
                    omp("taskwait")
            return seen
        """,
    )
    assert f() == [10]


def test_a_task_inside_a_task_gets_the_value_of_the_firstprivate_variable_of_the_first():
    """A nested task copies the value held by the enclosing task, not later values of the outer creator."""
    f = omp_function(
        """
        def f():
            seen = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    x = 1
                    with omp("task firstprivate(x)"):
                        with omp("task firstprivate(x)"):
                            with omp("critical"):
                                seen.append(x)
                        x = 2
                        omp("taskwait")
                    x = 3
                    omp("taskwait")
            return seen
        """,
    )
    assert f() == [1]


def test_the_copy_of_a_firstprivate_variable_is_not_shared_between_tasks():
    """A list is copied (shallow), so a task that appends to its copy does not change the original."""
    f = omp_function(
        """
        def f():
            items = [1]
            lengths = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    for _ in range(4):
                        with omp("task firstprivate(items)"):
                            items.append(2)
                            with omp("critical"):
                                lengths.append(len(items))
                    omp("taskwait")
            return items, lengths
        """,
    )
    assert f() == ([1], [2, 2, 2, 2])


def test_a_variable_that_the_region_declares_keeps_its_value_in_the_task():
    """`hola` is private to the `single` block: the task has the value that it had when it was created."""
    f = omp_function(
        """
        def f():
            seen = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    hola = 1
                    with omp("task"):
                        with omp("critical"):
                            seen.append(hola)
                    hola = 2
                    omp("taskwait")
            return seen
        """,
    )
    assert f() == [1]


def test_the_objects_that_a_task_takes_implicitly_are_shared_not_copied():
    """The task takes the reference: the list of the region and the list that is a parameter are the same."""
    f = omp_function(
        """
        @omp
        def create(results, i):
            with omp("task"):
                results.append(i)


        def f():
            flag = None
            results = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    flag = [False]
                    with omp("task"):
                        flag[0] = True
                    omp("taskwait")
                    for i in range(3):
                        create(results, i)
            return flag, sorted(results)
        """,
    )
    assert f() == ([True], [0, 1, 2])


def test_declare_reduction_changes_how_a_firstprivate_variable_is_copied():
    """The copy of `firstprivate` is the `__new__` of the type: here the list is shared instead of copied."""
    f = omp_function(
        """
        def f():
            omp("declare reduction(__new__ : list : omp_out = omp_in)")
            flag: list = [False]
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    with omp("task firstprivate(flag)"):
                        flag[0] = True
                    omp("taskwait")
            return flag
        """,
    )
    assert f() == [True]


@pytest.mark.parametrize("annotation", ["int", '"int"', "object"])
def test_a_firstprivate_variable_with_a_type_is_copied_when_the_task_is_created(annotation):
    """An immutable type is assigned and the type can be written as a name or as a string."""
    f = omp_function(
        """
        def f():
            x: $annotation = 1
            inside = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    with omp("task firstprivate(x)"):
                        inside.append(x)
                    x = 2
                    omp("taskwait")
            return inside
        """,
        annotation=annotation,
    )
    assert f() == [1]


def test_a_variable_that_the_task_assigns_is_not_copied_implicitly():
    """Only the variables that a task reads are firstprivate by default: this one may not even have a value."""
    f = omp_function(
        """
        def f():
            out = []
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    for i in range(3):
                        with omp("task"):
                            i = 100
                            with omp("critical"):
                                out.append(i)
                    omp("taskwait")
            return out
        """,
    )
    assert f() == [100, 100, 100]


# ---- if, final, priority, untied, mergeable ----------------------------------------------------------------------


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_a_task_with_a_false_if_is_executed_at_once_by_the_creating_thread(threads):
    """A false if clause makes the task undeferred: the creating thread runs it before continuing."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    me = omp_get_thread_num()
                    with omp("task if(False)"):
                        out.append(("task", omp_get_thread_num() == me))
                    out.append("after")
        """,
        threads=threads,
    )
    out = []
    f(out)
    assert out == [("task", True), "after"]


@pytest.mark.parametrize(("n", "undeferred"), [(1, True), (10, False)])
def test_the_if_clause_is_evaluated_when_the_task_is_created(n, undeferred):
    """The expression is false for `n == 1`: the task is executed before the next statement."""
    f = omp_function(
        """
        def f(n, out):
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    with omp("task if(n > 5)"):
                        out.append("task")
                    out.append("after")
        """,
    )
    out = []
    f(n, out)
    if undeferred:
        assert out == ["task", "after"]
    else:
        assert sorted(out) == ["after", "task"]


@pytest.mark.parametrize("threads", TEAM_SIZES)
def test_the_descendants_of_a_final_task_are_executed_at_once_by_the_thread_of_the_task(threads):
    """The final task itself is deferred, but the tasks that it creates (and theirs) are included."""
    f = omp_function(
        """
        def f(out, outside):
            with omp("parallel num_threads($threads)"):
                with omp("single"):
                    with omp("task final(True)"):
                        me = omp_get_thread_num()
                        out.append(("task", omp_in_final(), True))
                        with omp("task"):
                            out.append(("child", omp_in_final(), omp_get_thread_num() == me))
                            with omp("task"):
                                out.append(("grandchild", omp_in_final(), omp_get_thread_num() == me))
                        out.append(("end of task", omp_in_final(), True))
                    outside.append(omp_in_final())
                    omp("taskwait")
        """,
        threads=threads,
    )
    out, outside = [], []
    f(out, outside)
    assert out == [
        ("task", True, True),
        ("child", True, True),
        ("grandchild", True, True),
        ("end of task", True, True),
    ]
    assert outside == [False]


def test_a_task_with_a_false_final_is_not_final():
    """With final(False) the task is not a final task, so omp_in_final() returns False inside it."""
    f = omp_function(
        """
        def f(out):
            with omp("parallel num_threads(2)"):
                with omp("single"):
                    with omp("task final(False)"):
                        out.append(omp_in_final())
                    omp("taskwait")
        """,
    )
    out = []
    f(out)
    assert out == [False]


@pytest.mark.parametrize("clause", ["priority(0)", "priority(5)", "untied", "mergeable", "priority(3) untied mergeable"])
def test_the_clauses_that_do_not_change_the_result_are_accepted(clause):
    """Priority, untied and mergeable are hints the runtime may ignore, so the result is unchanged."""
    f = omp_function(
        """
        def f():
            out = []
            with omp("parallel num_threads(3)"):
                with omp("single"):
                    for _ in range(4):
                        with omp("task $clause"):
                            with omp("critical"):
                                out.append(1)
                    omp("taskwait")
            return len(out)
        """,
        clause=clause,
    )
    assert f() == 4


# ---- errors ------------------------------------------------------------------------------------------------------


def test_the_depend_clause_is_not_implemented():
    """The depend clause is not supported, so it is rejected with a clear error instead of being ignored."""
    with pytest.raises(SyntaxError, match="depend"):
        omp_function(
            """
            def f():
                x = 0
                with omp("parallel"):
                    with omp("single"):
                        with omp("task depend(out: x)"):
                            pass
            """,
        )


def test_a_task_needs_a_block():
    """The task construct applies to a structured block, so the call form without a with block is rejected."""
    with pytest.raises(SyntaxError, match="block"):
        omp_function(
            """
            def f():
                with omp("parallel"):
                    omp("task")
            """,
        )


def test_the_block_of_a_task_cannot_return():
    """A structured block cannot be left with return, because the task runs apart from its creator."""
    with pytest.raises(SyntaxError):
        omp_function(
            """
            def f():
                with omp("parallel"):
                    with omp("single"):
                        with omp("task"):
                            return 1
            """,
        )
