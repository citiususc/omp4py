"""Data-sharing attributes of a parallel region: `shared`, `private`, `firstprivate` and `default`.

A shared variable is the same for every thread, a private one is a different variable in each thread, and a
firstprivate one is a private variable that starts with the value that the original had. The private copies do not
exist after the region. `default` gives the attribute to the variables that no clause names.
"""

import textwrap

import pytest

from test.helpers import omp_function

# ---- shared ------------------------------------------------------------------------------------------------------


def test_variables_are_shared_by_default():
    """With no data-sharing clause a variable is shared, so a write in the region reaches the original."""
    f = omp_function(
        """
        def f():
            x = 0
            with omp("parallel num_threads(3)"):
                x = 1
            return x
        """,
    )
    assert f() == 1


def test_shared_clause():
    """A variable in shared() is the same for all threads, so a write in the region reaches the original."""
    f = omp_function(
        """
        def f():
            x = 0
            with omp("parallel shared(x) num_threads(3)"):
                x = 1
            return x
        """,
    )
    assert f() == 1


def test_shared_objects_are_the_same_for_every_thread():
    """A shared object is one single object: the appends of all the threads end up in the same list."""
    f = omp_function(
        """
        def f(items):
            with omp("parallel num_threads(4)"):
                items.append(omp_get_thread_num())
        """,
    )
    items = []
    f(items)
    assert sorted(items) == [0, 1, 2, 3]


# ---- private -----------------------------------------------------------------------------------------------------


def test_private_copies_do_not_exist_after_the_region():
    """A private variable is a new one in the region, and the original keeps its value after it."""
    f = omp_function(
        """
        def f():
            x = 0
            with omp("parallel private(x) num_threads(3)"):
                x = 1
            return x
        """,
    )
    assert f() == 0


def test_every_thread_has_its_own_private_variable():
    """Each thread writes its number in its copy, waits for the others and finds that its copy was not changed."""
    f = omp_function(
        """
        def f(out):
            x = -1
            with omp("parallel private(x) num_threads(4)"):
                x = omp_get_thread_num()
                omp("barrier")
                out.append(x == omp_get_thread_num())
        """,
    )
    out = []
    f(out)
    assert out == [True] * 4


# ---- firstprivate ------------------------------------------------------------------------------------------------


def test_firstprivate_starts_with_the_value_of_the_original():
    """Each firstprivate copy is initialized with the value that the original has on entry."""
    f = omp_function(
        """
        def f(out):
            x = 2
            with omp("parallel firstprivate(x) num_threads(3)"):
                out.append(x)
        """,
    )
    out = []
    f(out)
    assert out == [2, 2, 2]


def test_firstprivate_changes_do_not_reach_the_original_or_the_other_threads():
    """A write to a firstprivate copy stays in that thread: neither the original nor the others see it."""
    f = omp_function(
        """
        def f(out):
            x = 10
            with omp("parallel firstprivate(x) num_threads(4)"):
                x += omp_get_thread_num()
                omp("barrier")
                out.append(x - 10 == omp_get_thread_num())
            return x
        """,
    )
    out = []
    assert f(out) == 10
    assert out == [True] * 4


# ---- how a firstprivate variable is copied -----------------------------------------------------------------------
# The copy is the `__new__` of the type: an assignment for the immutable types and a shallow copy for the rest.
# `declare reduction(__new__ : type : ...)` replaces it for the variables that are annotated with that type.

NESTED = """
import copy


def f():
    $declare
    x: list = [[0]]
    with omp("$construct firstprivate(x)"):
        x[0].append(1)                      # changes the inner list, which a shallow copy shares
    return x
"""


@pytest.mark.parametrize("construct", ["parallel num_threads(1)", "single"])
def test_a_shallow_copy_shares_the_inner_objects(construct):
    """By default a private copy is a shallow copy, so the inner objects are shared with the original."""
    f = omp_function(NESTED, declare="pass", construct=construct)
    assert f() == [[0, 1]]


@pytest.mark.parametrize("construct", ["parallel num_threads(1)", "single"])
def test_declare_reduction_gives_a_deep_copy(construct):
    """The user defines the copy of the type: here a deep copy, so the original does not change."""
    f = omp_function(
        NESTED,
        declare='omp("declare reduction(__new__ : list : omp_out = copy.deepcopy(omp_in))")',
        construct=construct,
    )
    assert f() == [[0]]


@pytest.mark.parametrize(
    "body",
    [
        """
        with omp("for firstprivate(x)"):
            for _ in range(1):
                x[0].append(1)
        """,
        """
        with omp("sections firstprivate(x)"):
            with omp("section"):
                x[0].append(1)
        """,
    ],
    ids=["for", "sections"],
)
def test_declare_reduction_copy_is_used_by_the_worksharing_constructs(body):
    """The user-defined copy (declare reduction) also applies to firstprivate in for and sections."""
    source = """
        import copy


        def f():
            omp("declare reduction(__new__ : list : omp_out = copy.deepcopy(omp_in))")
            x: list = [[0]]
            with omp("parallel num_threads(1)"):
$body
            return x
        """
    indented = textwrap.indent(textwrap.dedent(body).strip(), " " * 16)
    f = omp_function(source.replace("$body", indented))
    assert f() == [[0]]


def test_declare_reduction_copy_is_used_by_every_thread():
    """Every thread of the team gets its own deep copy, so the original list is not modified."""
    f = omp_function(
        """
        import copy


        def f(out):
            omp("declare reduction(__new__ : list : omp_out = copy.deepcopy(omp_in))")
            x: list = [[0]]
            with omp("parallel firstprivate(x) num_threads(4)"):
                x[0].append(omp_get_thread_num())
                with omp("critical"):
                    out.append(x[0])
            return x
        """,
    )
    out = []
    assert f(out) == [[0]]
    assert sorted(out) == [[0, 0], [0, 1], [0, 2], [0, 3]]


# ---- default -----------------------------------------------------------------------------------------------------


def test_default_shared():
    """default(shared) makes shared the variables that no clause names."""
    f = omp_function(
        """
        def f():
            x = 0
            with omp("parallel default(shared) shared(x) num_threads(2)"):
                x = 1
            return x
        """,
    )
    assert f() == 1


def test_default_none_needs_every_variable_in_a_clause():
    """default(none) accepts the region when every variable that it uses is named in a clause."""
    f = omp_function(
        """
        def f():
            x = 0
            with omp("parallel default(none) shared(x) num_threads(2)"):
                x = 1
            return x
        """,
    )
    assert f() == 1


def test_default_none_with_a_variable_that_is_not_in_a_clause():
    """default(none) rejects, at compile time, a variable of the block that no clause names."""
    with pytest.raises(SyntaxError):
        omp_function(
            """
            def f():
                x = 0
                with omp("parallel default(none)"):
                    x = 1
            """,
        )


def test_default_none_allows_variables_that_only_exist_in_the_block():
    """default(none) does not apply to variables created inside the block: they are private by nature."""
    f = omp_function(
        """
        def f():
            x = 0
            with omp("parallel default(none) num_threads(2)"):
                y = 1
            return x
        """,
    )
    assert f() == 0


@pytest.mark.parametrize(
    "directive",
    [
        "parallel for default(none) lastprivate(x) num_threads(2)",
        "parallel for default(none) shared(x) num_threads(1)",
    ],
)
def test_default_none_in_a_combined_loop(directive):
    """default(none) works in parallel for, where the loop variable needs no clause and x is named in one."""
    f = omp_function(
        f"""
        def f():
            x = 0
            with omp("{directive}"):
                for i in range(10):
                    x = 1
            return x
        """,
    )
    assert f() == 1


def test_default_none_in_a_combined_sections():
    """default(none) works in parallel sections when the written variable is named in a clause."""
    f = omp_function(
        """
        def f():
            x = 0
            with omp("parallel sections default(none) lastprivate(x) num_threads(2)"):
                with omp("section"):
                    x = 1
            return x
        """,
    )
    assert f() == 1


def test_default_firstprivate():
    """default(firstprivate) gives each thread a copy of the unnamed variables; originals are unchanged."""
    f = omp_function(
        """
        def f(out):
            x = 5
            y = 7
            with omp("parallel default(firstprivate) shared(out) num_threads(3)"):
                x += 1
                out.append((x, y))
            return x, y
        """,
    )
    out = []
    assert f(out) == (5, 7)
    assert out == [(6, 7)] * 3


def test_default_firstprivate_with_a_clause_that_names_a_variable():
    """The clauses that name a variable win over `default`: here `total` is reduced, not firstprivate."""
    f = omp_function(
        """
        def f():
            total = 0
            step = 2
            with omp("parallel reduction(+:total) default(firstprivate) num_threads(3)"):
                total += step
            return total
        """,
    )
    assert f() == 6


def test_default_firstprivate_in_a_combined_loop_with_a_reduction():
    """default(firstprivate) coexists with a reduction: the reduction variable is not made firstprivate."""
    f = omp_function(
        """
        def f(n):
            total = 0
            width = 0.5
            with omp("parallel for reduction(+:total) default(firstprivate) num_threads(3)"):
                for i in range(n):
                    total += i * width
            return total
        """,
    )
    assert f(10) == sum(range(10)) * 0.5


def test_default_private():
    """default(private) gives each thread its own copy of the unnamed variables; originals are unchanged."""
    f = omp_function(
        """
        def f():
            x = 5
            with omp("parallel default(private) num_threads(3)"):
                x = 1
            return x
        """,
    )
    assert f() == 5


# ---- invalid clauses ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "clauses",
    ["private(x) shared(x)", "shared(x) shared(x)", "private(x) firstprivate(x)", "private(x, x)"],
)
def test_a_variable_cannot_appear_twice_in_data_clauses(clauses):
    """A variable may appear in at most one data-sharing clause, otherwise the directive is a syntax error."""
    with pytest.raises(SyntaxError):
        omp_function(
            f"""
            def f():
                x = 0
                with omp("parallel {clauses}"):
                    x = 1
            """,
        )


@pytest.mark.parametrize("clause", ["shared", "private", "firstprivate"])
def test_a_variable_in_a_clause_must_exist(clause):
    """A data-sharing clause naming a variable that does not exist in the function is a syntax error."""
    with pytest.raises(SyntaxError):
        omp_function(
            f"""
            def f():
                x = 0
                with omp("parallel {clause}(y)"):
                    x = 1
            """,
        )
