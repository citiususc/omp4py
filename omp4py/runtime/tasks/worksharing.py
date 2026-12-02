"""Runtime implementations of OpenMP worksharing constructs.

This module provides the runtime logic used by code generated from OpenMP
worksharing directives such as `for`, `sections`, `single`, and `ordered`.

It is responsible for distributing loop iterations between threads,
coordinating execution order, synchronizing implicit barriers, and sharing
state between worker threads during a parallel region.

The implementation supports the main OpenMP scheduling policies, including
static, dynamic, guided, and runtime scheduling. It also provides the
internal data structures required to manage collapsed loops, ordered loop
regions, section dispatching, and `copyprivate` data exchange.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.atomic import AtomicInt, AtomicObject
from omp4py.runtime.lowlevel.mutex import Event
from omp4py.runtime.lowlevel.numeric import new_pyint_array, pyint, pyint_array
from omp4py.runtime.tasks.context import TaskContext, omp_ctx
from omp4py.runtime.tasks.mastersync import barrier
from omp4py.runtime.tasks.task import Task, instanceof

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = [
    "ForBounds",
    "SingleCopyPrivate",
    "for_bounds",
    "for_end",
    "for_init",
    "for_last",
    "for_next_dynamic",
    "for_next_guided",
    "for_next_runtime",
    "for_next_static",
    "ordered_start",
    "sections_end",
    "sections_init",
    "sections_next",
    "single_copy_get",
    "single_copy_notify",
    "single_copy_wait",
    "single_end",
    "single_init",
]
# END_CYTHON_IGNORE

_static = ord("s")
_dynamic = ord("d")
_guided = ord("g")
_runtime = ord("r")

# bounds rs fields
_r_start = 0
_r_stop = 1
_r_step = 2
_r_mod = 3
_r_div = 4
_r_off = 5
_rs_len = 6


class ForShared:
    """Shared state for `for` execution.

    Attributes:
        count (AtomicInt): Atomic counter used to assign dynamic schedules loop chunks.
    """
    count: AtomicInt

    @staticmethod
    def new(count: pyint) -> ForShared:
        """Create a shared for object.

        Args:
            count (pyint): Initial iteration value.

        Returns:
            ForShared: Initialized shared state.
        """
        obj: ForShared = ForShared.__new__(ForShared)
        obj.count = AtomicInt.new(count)
        return obj


class OrderedShared:
    """Shared state for ordered loop execution.

    The ordered regions run in the order of the loop chunks: a chunk can execute its ordered regions when no other
    thread can still run an earlier chunk. For that, every thread publishes in `starts` the start of its current
    chunk when it gets it. A thread that is between two chunks keeps the start of the previous one, which is never
    greater than the start of the next, so nobody gets ahead of it. The counter values are multiplied by the
    direction of the loop (-1 for a negative step), so they always grow.

    Attributes:
        starts (pyint_array): Per thread, start of its current chunk.
        waiters (AtomicInt): Number of threads waiting for their turn.
        event (AtomicObject[Event]): Event used to wake waiting threads.
    """
    starts: pyint_array
    waiters: AtomicInt
    event: AtomicObject[Event]

    @staticmethod
    def new(count: pyint, threads: pyint) -> OrderedShared:
        """Create ordered synchronization state.

        Args:
            count (pyint): Counter value where the first chunk starts.
            threads (pyint): Number of threads of the team.

        Returns:
            OrderedShared: Initialized ordered state.
        """
        obj: OrderedShared = OrderedShared.__new__(OrderedShared)
        obj.starts = new_pyint_array(threads)
        i: pyint
        for i in range(threads):
            obj.starts[i] = count
        obj.waiters = AtomicInt.new(0)
        obj.event = AtomicObject.new()
        obj.event.set(Event.new())
        return obj


class ForBounds:
    """Loop iteration bounds and scheduling state.

    Attributes:
        init (pyint): First iteration of the current chunk.
        end (pyint): End limit of the current chunk.
        it (pyint): Remaining iterations for collapsed ordered loops.
        step (pyint): Distance between assigned chunks.
        count (pyint): Internal scheduler counter.
        chunk (pyint): Chunk size for each assignment.
        its (pyint): Total flattened iteration count.
        collapse (pyint): Number of collapsed loops.
        rs (pyint_array): Internal range metadata buffer.
        ordered (bool): Whether the loop has the `ordered` clause.
    """
    init: pyint
    end: pyint
    it: pyint
    step: pyint
    count: pyint
    chunk: pyint
    its: pyint
    collapse: pyint
    rs: pyint_array
    ordered: bool


class ForTask(Task):
    """Task context used by a `for` worksharing region.

    Attributes:
        bounds (ForBounds): Loop bounds assigned to the task.
        kind (Callable[[ForBounds], bool]): Scheduling function in use.
        shared_count (AtomicInt | None): Shared counter for dynamic schedules.
        ordered (OrderedShared | None): Ordered execution state.
        entered (bool): Whether the task has already got the turn of the ordered regions in its current chunk.
    """
    bounds: ForBounds
    kind: Callable[[ForBounds], bool]
    shared_count: AtomicInt | None
    ordered: OrderedShared | None
    entered: bool

    @staticmethod
    def new(ctx: TaskContext, bounds: ForBounds) -> ForTask:
        """Create a loop task context.

        Args:
            ctx (TaskContext): Current task context.
            bounds (ForBounds): Loop bounds data.

        Returns:
            ForTask: Initialized task.
        """
        obj: ForTask = ForTask.__new__(ForTask)
        obj._new_task(ctx.task.shared, ctx.task.env, ctx.task.team, ctx.task)
        obj.bounds = bounds
        obj.kind = for_next_static
        obj.ordered = None
        obj.shared_count = None
        obj.entered = False
        return obj


def for_bounds(collapse: pyint) -> ForBounds:
    """Create a loop bounds container.

    Allocates and initializes the internal structure used to store loop
    iteration data, including support for collapsed nested loops.

    Args:
        collapse (pyint): Number of collapsed loops.

    Returns:
        ForBounds: Initialized bounds object.
    """
    bounds: ForBounds = ForBounds.__new__(ForBounds)
    bounds.collapse = collapse
    bounds.rs = new_pyint_array(collapse * _rs_len)
    return bounds


def set_bounds(bounds: ForBounds) -> None:
    """Compute internal loop iteration metadata.

    Prepares the flattened iteration space used by the runtime scheduler,
    including offsets, divisors, and total iteration count.

    Args:
        bounds (ForBounds): Loop bounds structure to update.
    """
    mod: pyint = 1
    i: pyint
    for i in range(bounds.collapse - 1, -1, -1):
        start: pyint = bounds.rs[_rs_len * i + _r_start]
        stop: pyint = bounds.rs[_rs_len * i + _r_stop]
        step: pyint = bounds.rs[_rs_len * i + _r_step]

        bounds.rs[_rs_len * i + _r_div] = ((stop - start + step - (1 if step > 0 else -1)) // step) * mod
        bounds.rs[_rs_len * i + _r_off] = mod
        mod = bounds.rs[_rs_len * i + _r_div]

    bounds.its = mod
    bounds.it = bounds.init = bounds.end = 0


def for_init(bounds: ForBounds, modifier: pyint, schedule: pyint, chunk: pyint, ordered: pyint) -> None:
    """Initialize a `for` worksharing region.

    Creates the task state for the loop, resolves scheduling policy,
    computes chunk sizes, and registers shared state required by the team.

    Args:
        bounds (ForBounds): Loop bounds information.
        modifier (pyint): Scheduling modifier.
        schedule (pyint): Scheduling kind.
        chunk (pyint): Requested chunk size.
        ordered (pyint): Whether ordered execution is enabled.
    """
    ctx = omp_ctx()
    task = ForTask.new(ctx, bounds)
    set_bounds(bounds)
    bounds.count = 0
    bounds.ordered = ordered > 0

    if schedule == _runtime:
        run_sched = ctx.icvs.run_sched
        chunk = run_sched.chunksize
        schedule = run_sched.type
        if schedule == _dynamic:
            task.kind = for_next_dynamic
        elif schedule == _guided:
            task.kind = for_next_guided
        else:
            task.kind = for_next_static

    if chunk < 0:
        chunk = (bounds.its + ctx.icvs.team_size - 1) // ctx.icvs.team_size if schedule == _static else 1
        if chunk < 1:  # empty loop: a chunk of 0 iterations would never advance
            chunk = 1
    if bounds.collapse == 1:
        bounds.count = bounds.rs[_r_start]
        # the counter holds values of the loop variable: the chunk is a multiple of the step
        chunk *= bounds.rs[_r_step]

    bounds.step = chunk
    bounds.chunk = chunk

    if schedule == _static:
        bounds.step *= ctx.icvs.team_size - 1
        bounds.count += bounds.chunk * ctx.thread_num - bounds.step
    else:
        task.shared_count = cython.cast(
            ForShared,
            ctx.task.shared.get(ForShared) or ctx.task.shared.sync(ForShared.new(bounds.count)),
        ).count

    if ordered:
        ordered_count: pyint = (bounds.rs[_r_start] if bounds.collapse == 1 else 0) * (-1 if chunk < 0 else 1)
        task.ordered = cython.cast(
            OrderedShared,
            ctx.task.shared.get(OrderedShared)
            or ctx.task.shared.sync(OrderedShared.new(ordered_count, ctx.icvs.team_size)),
        )

    ctx.push(task)


def for_next_runtime(bounds: ForBounds) -> bool:
    """Get the next loop chunk using runtime scheduling.

    Args:
        bounds (ForBounds): Loop bounds structure.

    Returns:
        bool: True if more iterations are available.
    """
    return cython.cast(ForTask, omp_ctx().task).kind(bounds)


def for_next_static(bounds: ForBounds) -> bool:
    """Get the next loop chunk using static scheduling.

    Args:
        bounds (ForBounds): Loop bounds structure.

    Returns:
        bool: True if more iterations are available.
    """
    bounds.count += bounds.step
    return fix_bounds(bounds)


def for_next_dynamic(bounds: ForBounds) -> bool:
    """Get the next loop chunk using dynamic scheduling.

    Args:
        bounds (ForBounds): Loop bounds structure.

    Returns:
        bool: True if more iterations are available.
    """
    task = cython.cast(ForTask, omp_ctx().task)
    shared_counter = cython.cast(AtomicInt, task.shared_count)
    bounds.count = shared_counter.fetch_add(bounds.step)
    return fix_bounds(bounds)


def for_next_guided(bounds: ForBounds) -> bool:
    """Get the next loop chunk using guided scheduling.

    Chunk sizes decrease over time while preserving a minimum size.

    Args:
        bounds (ForBounds): Loop bounds structure.

    Returns:
        bool: True if more iterations are available.
    """
    task = cython.cast(ForTask, omp_ctx().task)
    shared_count = cython.cast(AtomicInt, task.shared_count)
    step: pyint = 1 if bounds.collapse > 1 else bounds.rs[_r_step]
    stop: pyint = bounds.its if bounds.collapse > 1 else bounds.rs[_r_stop]
    num_threads: pyint = task.env.data.team_size
    min_iterations: pyint = bounds.step // step  # `bounds.step` keeps the chunk size of the clause

    while True:
        start: pyint = shared_count.get()
        n: pyint = (stop - start + step - (1 if step > 0 else -1)) // step  # iterations that are left
        q: pyint = (n + num_threads - 1) // num_threads

        if q < min_iterations:  # noqa: PLR1730
            q = min_iterations
        new_stop: pyint = start + q * step if q <= n else stop

        if shared_count.compare_exchange_weak(start, new_stop):
            bounds.count = start
            bounds.chunk = q * step  # in the units of the counter
            break

    return fix_bounds(bounds)


def for_last(bounds: ForBounds) -> bool:
    """Check for last execution of loop.

    Args:
        bounds (ForBounds): Loop bounds structure.

    Returns:
        bool: True if current thread executed last available iteration .
    """
    if bounds.collapse > 1:
        return bounds.end >= bounds.its

    return bounds.end == bounds.rs[_r_stop] and bounds.end != bounds.init


def for_end(nowait: bool) -> None:
    """Finish a `for` worksharing region.

    Applies the implicit barrier unless `nowait` is enabled and restores
    the previous task context.

    Args:
        nowait (bool): If True, skip the barrier.
    """
    if not nowait:
        barrier()
    omp_ctx().pop()


def fix_bounds(bounds: ForBounds) -> bool:
    """Update visible loop bounds for the current chunk.

    Converts the internal counter into the public iteration range used by
    generated loop code.

    Args:
        bounds (ForBounds): Loop bounds structure.

    Returns:
        bool: True if more iterations are available.
    """
    stop: pyint = bounds.rs[_r_stop]
    count: pyint = bounds.count
    bounds.count += bounds.chunk

    if bounds.ordered:  # publish where the chunk starts, and wake up the threads that wait for it
        ctx = omp_ctx()
        task = cython.cast(ForTask, ctx.task)
        ordered = cython.cast(OrderedShared, task.ordered)
        ordered.starts[ctx.thread_num] = count * (-1 if bounds.chunk < 0 else 1)
        task.entered = False
        if ordered.waiters.fetch_add(0) > 0:  # atomic, so a thread that is about to wait is not missed
            cython.cast(Event, ordered.event.exchange(Event.new())).notify()

    if bounds.collapse > 1:
        if count >= bounds.its:
            return False

        bounds.it = bounds.chunk
        bounds.init = bounds.chunk
        bounds.end = count + bounds.chunk  # where the chunk ends: `for_last` needs it
        bounds.rs[_r_mod] = count // bounds.rs[_r_off] * bounds.rs[_r_step]

        i: pyint = _rs_len
        for _ in range(1, bounds.collapse):
            bounds.rs[i + _r_mod] = count % bounds.rs[i + _r_div] // bounds.rs[i + _r_off] * bounds.rs[i + _r_step]
            i += _rs_len

    elif bounds.chunk > 0:
        if count >= stop:
            return False
        bounds.init = count
        if bounds.count > stop:
            bounds.end = stop
        else:
            bounds.end = bounds.count
    else:
        if count <= stop:
            return False
        bounds.init = count
        if bounds.count < stop:
            bounds.end = stop
        else:
            bounds.end = bounds.count

    return True


if cython.compiled:
    # Export the for_next function manually because cpdef prevents using a function pointer, which is required to
    # implement runtime scheduling.
    globals()["for_next_static"] = lambda bounds: for_next_static(bounds)  # noqa: PLW0108
    globals()["for_next_dynamic"] = lambda bounds: for_next_dynamic(bounds)  # noqa: PLW0108
    globals()["for_next_guided"] = lambda bounds: for_next_guided(bounds)  # noqa: PLW0108
    globals()["for_next_runtime"] = lambda bounds: for_next_runtime(bounds)  # noqa: PLW0108


def ordered_start() -> None:
    """Enter an ordered loop region.

    Blocks the current thread until it is allowed to execute the next
    ordered section of the loop.
    """
    ctx = omp_ctx()
    if not instanceof(ctx.task, ForTask):
        print(  # noqa: T201
            "error: 'ordered' directive used outside of a loop construct\n"
            "The 'ordered' directive must only appear inside a for-loop region.\n"
            "Aborting program.",
            file=sys.stderr,
        )
        os._exit(1)
    task = cython.cast(ForTask, ctx.task)
    ordered = task.ordered
    if ordered is None:
        print(  # noqa: T201
            "error: 'ordered' directive used without matching 'ordered' clause\n"
            "The 'ordered' directive requires the loop to be declared with an 'ordered' clause.\n"
            "Aborting program.",
            file=sys.stderr,
        )
        os._exit(1)

    if task.entered:
        return

    sign: pyint = -1 if task.bounds.chunk < 0 else 1
    expected: pyint = (task.bounds.count - task.bounds.chunk) * sign  # where the current chunk starts
    me: pyint = ctx.thread_num
    ordered.waiters.fetch_add(1)
    while True:
        # Get the event before checking the condition, so a notification can not be lost
        event = cython.cast(Event, ordered.event.get())
        turn: bool = True
        t: pyint
        for t in range(ctx.icvs.team_size):
            if t != me and ordered.starts[t] <= expected:  # that thread may still run an earlier chunk
                turn = False
                break
        if turn:
            break
        event.wait()
    ordered.waiters.fetch_add(-1)
    task.entered = True


class SectionsShared:
    """Shared state for `sections` execution.

    Attributes:
        count (AtomicInt): Atomic counter used to assign sections.
    """
    count: AtomicInt

    @staticmethod
    def new(n: pyint) -> SectionsShared:
        """Create shared sections state.

        Args:
            n (pyint): Number of sections.

        Returns:
            SectionsShared: Initialized shared state.
        """
        obj: SectionsShared = SectionsShared.__new__(SectionsShared)
        obj.count = AtomicInt.new(n)
        return obj


class SectionsTask(Task):
    """Task context used by a `sections` region.

    Attributes:
        sections_shared (SectionsShared): Shared section scheduler state.
    """
    sections_shared: SectionsShared

    @staticmethod
    def new(ctx: TaskContext, sections_shared: SectionsShared) -> SectionsTask:
        """Create a sections task context.

        Args:
            ctx (TaskContext): Current task context.
            sections_shared (SectionsShared): Shared sections state.

        Returns:
            SectionsTask: Initialized task.
        """
        obj: SectionsTask = SectionsTask.__new__(SectionsTask)
        obj._new_task(ctx.task.shared, ctx.task.env, ctx.task.team, ctx.task)
        obj.sections_shared = sections_shared
        return obj


def sections_init(sections: pyint) -> None:
    """Initialize a `sections` worksharing region.

    Args:
        sections (pyint): Number of sections available.
    """
    ctx = omp_ctx()
    task = SectionsTask.new(
        ctx,
        cython.cast(
            SectionsShared,
            ctx.task.shared.get(SectionsShared) or ctx.task.shared.sync(SectionsShared.new(sections)),
        ),
    )

    ctx.push(task)


def sections_next() -> pyint:
    """Get the next available section index.

    Returns:
        pyint: Section identifier, or `0` when no sections remain.
    """
    n: pyint = cython.cast(SectionsTask, omp_ctx().task).sections_shared.count.fetch_sub(1)
    if n < 0:
        return 0
    return n


def sections_end(nowait: bool) -> None:
    """Finish a `sections` region.

    Applies the implicit barrier unless `nowait` is enabled.

    Args:
        nowait (bool): If True, skip the barrier.
    """
    if not nowait:
        barrier()
    omp_ctx().pop()


class SingleCopyPrivate:
    """Linked storage used for `copyprivate` variables.

    Attributes:
        v0 (object): Stored value slot 0.
        v1 (object): Stored value slot 1.
        v2 (object): Stored value slot 2.
        v3 (object): Stored value slot 3.
        v4 (object): Stored value slot 4.
        v5 (object): Stored value slot 5.
        v6 (object): Stored value slot 6.
        v7 (object): Stored value slot 7.
        next (SingleCopyPrivate | None): Next storage block.
    """
    v0: object
    v1: object
    v2: object
    v3: object
    v4: object
    v5: object
    v6: object
    v7: object
    next: SingleCopyPrivate | None

    @staticmethod
    def new(nvars: pyint) -> SingleCopyPrivate:
        """Create storage for `copyprivate` variables.

        Args:
            nvars (pyint): Number of variables to store.

        Returns:
            SingleCopyPrivate: Allocated storage chain.
        """
        obj: SingleCopyPrivate = SingleCopyPrivate.__new__(SingleCopyPrivate)
        if (nvars - 8) > 0:
            obj.next = SingleCopyPrivate.new(nvars - 8)
        return obj


class SingleShared:
    """Shared state for a `single` region.

    Attributes:
        count (AtomicInt): Selects the first thread entering the region.
        event (Event | None): Notification event for `copyprivate` data.
        copyprivate (SingleCopyPrivate | None): Shared copied values.
    """
    count: AtomicInt
    event: Event | None
    copyprivate: SingleCopyPrivate | None

    @staticmethod
    def new(copyprivate: bool) -> SingleShared:
        """Create shared `single` state.

        Args:
            copyprivate (bool): Whether copyprivate support is needed.

        Returns:
            SingleShared: Initialized shared state.
        """
        obj: SingleShared = SingleShared.__new__(SingleShared)
        obj.count = AtomicInt.new(1)
        obj.event = Event.new() if copyprivate else None
        obj.copyprivate = None
        return obj


class SingleTask(Task):
    """Task context used by a `single` region.

    Attributes:
        single_shared (SingleShared): Shared single-region state.
    """
    single_shared: SingleShared

    @staticmethod
    def new(ctx: TaskContext, single_shared: SingleShared) -> SingleTask:
        """Create a single task context.

        Args:
            ctx (TaskContext): Current task context.
            single_shared (SingleShared): Shared single state.

        Returns:
            SingleTask: Initialized task.
        """
        obj: SingleTask = SingleTask.__new__(SingleTask)
        obj._new_task(ctx.task.shared, ctx.task.env, ctx.task.team, ctx.task)
        obj.single_shared = single_shared
        return obj


def single_init(copyprivate: bool) -> bool:
    """Initialize a `single` region.

    Selects one thread to execute the single block and optionally prepares
    storage for `copyprivate` values.

    Args:
        copyprivate (bool): Whether copyprivate support is required.

    Returns:
        bool: True for the selected thread, False for others.
    """
    ctx = omp_ctx()
    task = SingleTask.new(
        ctx,
        cython.cast(
            SingleShared,
            ctx.task.shared.get(SingleShared) or ctx.task.shared.sync(SingleShared.new(copyprivate)),
        ),
    )

    ctx.push(task)
    return task.single_shared.count.fetch_sub(1) > 0


def single_end(nowait: bool) -> None:
    """Finish a `single` region.

    Applies the implicit barrier unless `nowait` is enabled.

    Args:
        nowait (bool): If True, skip the barrier.
    """
    if not nowait:
        barrier()
    omp_ctx().pop()


def single_copy_get(nvars: pyint) -> SingleCopyPrivate:
    """Create storage for `copyprivate` variables.

    Args:
        nvars (pyint): Number of variables to store.

    Returns:
        SingleCopyPrivate: Storage container.
    """
    shared = cython.cast(SingleTask, omp_ctx().task).single_shared
    shared.copyprivate = SingleCopyPrivate.new(nvars)
    return shared.copyprivate


def single_copy_notify() -> None:
    """Notify waiting threads that `copyprivate` data is ready."""
    shared = cython.cast(SingleTask, omp_ctx().task).single_shared
    cython.cast(Event, shared.event).notify()


def single_copy_wait() -> SingleCopyPrivate:
    """Wait for `copyprivate` data and return it.

    Returns:
        SingleCopyPrivate: Shared copied values.
    """
    shared = cython.cast(SingleTask, omp_ctx().task).single_shared
    cython.cast(Event, shared.event).wait()
    return cython.cast(SingleCopyPrivate, shared.copyprivate)
