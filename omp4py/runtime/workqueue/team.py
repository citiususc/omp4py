"""The state that the threads of a team share to synchronize and to run tasks.

A `Team` is created for every parallel region of more than one thread. It holds what the threads use together: one
`TaskQueue` per thread, the random numbers that pick the thread to steal from, the slots where the idle threads sleep
and the barrier of the team. It knows nothing about what a task is: the tasks are objects that the scheduler
(`tasks/scheduler`) pushes and executes.

**The barrier.** The threads count their arrival and the last one ends the barrier, which opens the next one: a
generation counter tells a thread that the barrier it waits at has ended. While the team has not queued any task,
that is all. Once it has (`used`), a barrier ends when all the threads have arrived and no task is left. The queues
cannot tell that (the private zone of a queue is invisible to the other threads), so the team uses the protocol of
the LLVM OpenMP runtime. Every barrier has an `Epoch` with `unfinished`, the number of threads that may still run or
create tasks, which starts at the size of the team:

- A thread that has reached the barrier, has no task to run and has no unfinished child, decrements `unfinished`.
- A thread that has decremented it and steals a task increments it **before** it takes the task, so that the counter
  cannot be zero while a task is running.
- `unfinished == 0` means that every thread has arrived and that nothing is running or queued.

A thread that is slow can still be looking at the epoch of a barrier that the others have left, so each barrier has
its own `Epoch` object (the thread keeps the reference): the counter of a finished barrier is never reused. At most
two barriers are alive at the same time, so the team keeps two slots and the thread that ends a barrier puts a new
epoch in its slot for the barrier after the next one.

A thread that waits sleeps (see `Sleepers`) and is woken up when a task is queued, when the last child of its task
ends or when the barrier ends.
"""

from __future__ import annotations

import typing

import cython

# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.atomic import AtomicFlag, AtomicInt, AtomicObject
from omp4py.runtime.lowlevel.cpu import cpu_safepoint, cpu_yield
from omp4py.runtime.lowlevel.mutex import Event
from omp4py.runtime.workqueue.queue import TaskQueue
from omp4py.runtime.workqueue.rng import Rng
from omp4py.runtime.workqueue.sleeper import Sleepers

if typing.TYPE_CHECKING:
    from omp4py.runtime.lowlevel.numeric import pyint

# END_CYTHON_IMPORTS

# BEGIN_CYTHON_IGNORE
__all__ = ["Epoch", "Team"]


def _q_push(team: Team, i: pyint, task: object) -> bool:
    """Push a task in the queue of a thread. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.
        task (object): The task.

    Returns:
        bool: `False` if the queue is full.
    """
    return team.queues[i].push(task)


def _q_pop(team: Team, i: pyint) -> object:
    """Pop from the queue of a thread. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.

    Returns:
        object: The task or `None`.
    """
    return team.queues[i].pop()


def _q_pop_above(team: Team, i: pyint, base: pyint) -> object:
    """Pop from the queue of a thread, if the task is above a mark. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.
        base (pyint): Lowest index of the tasks that can be taken.

    Returns:
        object: The task or `None`.
    """
    return team.queues[i].pop_above(base)


def _q_tail(team: Team, i: pyint) -> pyint:
    """Give the index of the next task of the queue of a thread. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.

    Returns:
        pyint: The index.
    """
    return team.queues[i].tail()


def _q_steal_if(team: Team, i: pyint, ancestor: object) -> object:
    """Steal from the queue of a thread, if the task descends from another. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.
        ancestor (object): The task that has to contain the one that is taken.

    Returns:
        object: The task or `None`.
    """
    return team.queues[i].steal_if(ancestor)


def _q_has_descendant(team: Team, i: pyint, ancestor: object) -> bool:
    """Look at the queue of a thread, without taking the task that `_q_steal_if` would take.

    The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.
        ancestor (object): The task that has to contain the oldest one.

    Returns:
        bool: `True` if it does.
    """
    return team.queues[i].has_descendant(ancestor)


def _q_steal(team: Team, i: pyint) -> object:
    """Steal from the queue of a thread. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.

    Returns:
        object: The task or `None`.
    """
    return team.queues[i].steal()


def _q_stealable(team: Team, i: pyint) -> pyint:
    """Count the tasks that can be stolen from the queue of a thread. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.

    Returns:
        pyint: Number of tasks of the shared zone.
    """
    return team.queues[i].stealable()


def _q_raise_limit(team: Team, i: pyint) -> None:
    """Raise the limit of the queue of a thread. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Number of the thread.
    """
    team.queues[i].raise_limit()


def _epoch_put(team: Team, i: pyint, epoch: Epoch) -> None:
    """Put an epoch in a slot. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Slot.
        epoch (Epoch): The epoch.
    """
    team.epochs[i] = epoch


def _epoch_at(team: Team, i: pyint) -> Epoch:
    """Get an epoch slot. The compiled version is in the `.pxd`.

    Args:
        team (Team): The team.
        i (pyint): Slot.

    Returns:
        Epoch: The epoch.
    """
    return team.epochs[i]


# END_CYTHON_IGNORE

_INITIAL_SIZE = 64
_MIN_MAXIMUM = 256
_PER_THREAD_MAXIMUM = 64
_BARRIER_SPIN = 1000
_BARRIER_BUSY = 50
_SPIN_PASSIVE = 40
_YIELD_PASSIVE = 10
_SPIN_ACTIVE = 20000
_YIELD_ACTIVE = 1000
_SAFEPOINT_MASK = 15


class Epoch:
    """State of one barrier that waits for tasks.

    Attributes:
        unfinished (AtomicInt): Threads that may still run or create tasks.
        done (AtomicFlag): Set by the thread that ends the barrier, so that only one does.
    """

    unfinished: AtomicInt
    done: AtomicFlag

    @staticmethod
    def new(parties: pyint) -> Epoch:
        """Create the state of a barrier.

        Args:
            parties (pyint): Number of threads of the team.

        Returns:
            Epoch: State in which no thread has finished.
        """
        obj: Epoch = Epoch.__new__(Epoch)
        obj.unfinished = AtomicInt.new(parties)
        obj.done = AtomicFlag.new()
        return obj


class Team:
    """Queues, sleeping threads and barrier of the threads of a parallel region.

    Attributes:
        parties (pyint): Number of threads of the team.
        queues (list[TaskQueue]): Queue of each thread.
        rng (Rng): Random numbers to pick the victim of a steal.
        sleepers (Sleepers): Slots where the threads that wait sleep.
        used (AtomicInt): 1 once a task has been queued, 0 before. The barriers of a team that has not used it do not
            look for tasks.
        epochs (list[Epoch]): The epochs of the two alive barriers, the one of the barrier number `n` at `n & 1`.
        maximum (pyint): Most tasks that each queue holds.
        waiting (AtomicInt): Number of threads that have arrived at the barrier.
        gen (AtomicInt): Number of barriers that the team has passed.
        event (AtomicObject[Event]): Event that the threads wait on until the barrier ends or somebody interrupts it.
    """

    parties: pyint
    queues: list[TaskQueue]
    rng: Rng
    sleepers: Sleepers
    used: AtomicInt
    epochs: list[Epoch]
    maximum: pyint
    waiting: AtomicInt
    gen: AtomicInt
    event: AtomicObject[Event]

    @staticmethod
    def new(parties: pyint) -> Team:
        """Create the state of a team.

        Args:
            parties (pyint): Number of threads of the team, at least 2.

        Returns:
            Team: Team with no task, before its first barrier.
        """
        obj: Team = Team.__new__(Team)
        obj.parties = parties
        obj.maximum = max(_MIN_MAXIMUM, _PER_THREAD_MAXIMUM * parties)
        obj.queues = [TaskQueue.new(_INITIAL_SIZE, obj.maximum) for _ in range(parties)]
        obj.rng = Rng.new(parties, 2654435769)
        obj.sleepers = Sleepers.new(parties)
        obj.used = AtomicInt.new(0)
        obj.epochs = [Epoch.new(parties), Epoch.new(parties)]
        obj.waiting = AtomicInt.new(0)
        obj.gen = AtomicInt.new(0)
        obj.event = AtomicObject.new()
        obj.event.set(Event.new())
        return obj

    # ------------------------------------------------------------------------------------------------- tasks

    def push(self, tid: pyint, task: object) -> bool:
        """Queue a task in the queue of a thread, and wake up the threads that have to know.

        The first task of the team wakes up the threads that wait in a barrier, so that they look for tasks. The next
        ones wake up one sleeping thread, if there is any.

        Args:
            tid (pyint): Number of the thread that creates the task.
            task (object): The task.

        Returns:
            bool: `False` if the queue is full and the caller has to execute the task.
        """
        if not _q_push(self, tid, task):
            return False
        if self.used.get() == 0 and self.used.exchange(1) == 0:
            self._interrupt()
        elif self.sleepers.any_sleeping():
            self.sleepers.wake_one(tid)
        return True

    def grow(self, tid: pyint) -> None:
        """Let the queue of a thread hold more tasks.

        Args:
            tid (pyint): Number of the thread.
        """
        _q_raise_limit(self, tid)

    def pop(self, tid: pyint) -> object:
        """Take the newest task of the queue of a thread.

        Args:
            tid (pyint): Number of the thread.

        Returns:
            object: The task, or `None` if the queue is empty.
        """
        return _q_pop(self, tid)

    def pop_above(self, tid: pyint, base: pyint) -> object:
        """Take the newest task of the queue of a thread, if it was queued after the mark.

        The tasks that a thread queues while a task is running in it are the descendants of that task, so a task that
        waits can take only those, which is what the standard allows it to start (see `Task.children_base`).

        Args:
            tid (pyint): Number of the thread.
            base (pyint): The mark, as `tail` gave it.

        Returns:
            object: The task, or `None` if there is none above the mark.
        """
        return _q_pop_above(self, tid, base)

    def tail(self, tid: pyint) -> pyint:
        """Give the mark of the queue of a thread: the index that the next task that it queues will have.

        Args:
            tid (pyint): Number of the thread.

        Returns:
            pyint: The mark.
        """
        return _q_tail(self, tid)

    def steal(self, tid: pyint, epoch: Epoch, finished: bool) -> object:
        """Take the oldest task of the queue of another thread.

        It looks at the other threads from a random one on, and it goes to the next one if a queue is empty or busy.

        Args:
            tid (pyint): Number of the thread that steals.
            epoch (Epoch): Epoch of the barrier where the thread is.
            finished (bool): Tells that the thread has counted itself as finished in the epoch. Then it counts itself
                as unfinished again before it takes the task, and it takes the count back if it takes nothing.

        Returns:
            object: The task, or `None` if there is nothing to steal.
        """
        n: pyint = self.parties
        v: pyint = self.rng.victim(tid, n)
        j: pyint
        task: object
        for j in range(n - 1):
            if _q_stealable(self, v) > 0:
                if finished:
                    epoch.unfinished.add(1)
                task = _q_steal(self, v)
                if task is not None:
                    return task
                if finished:
                    epoch.unfinished.sub(1)
            v += 1
            if v == n:
                v = 0
            if v == tid:
                v += 1
                if v == n:
                    v = 0
        return None

    def steal_descendant(self, tid: pyint, ancestor: object) -> object:
        """Take the oldest task of the queue of another thread, if it descends from a task.

        It is what a thread that waits in a `taskwait` does: it can only start descendants of the task that waits (the
        task that it starts is on top of the one that waits, see `tasks/scheduler`). It looks at the other threads from
        a random one on, and it goes to the next one if a queue is empty, busy or has another oldest task.

        Args:
            tid (pyint): Number of the thread that steals.
            ancestor (object): The task that waits. The tasks have to answer `descends_from(ancestor)`.

        Returns:
            object: The task, or `None` if there is nothing to steal.
        """
        n: pyint = self.parties
        v: pyint = self.rng.victim(tid, n)
        j: pyint
        task: object
        for j in range(n - 1):
            if _q_stealable(self, v) > 0:
                task = _q_steal_if(self, v, ancestor)
                if task is not None:
                    return task
            v += 1
            if v == n:
                v = 0
            if v == tid:
                v += 1
                if v == n:
                    v = 0
        return None

    def wake(self, tid: pyint) -> None:
        """Wake up a thread if it is sleeping, because the last child of its task has ended.

        Args:
            tid (pyint): Number of the thread.
        """
        if self.sleepers.any_sleeping():
            self.sleepers.wake(tid)

    # ------------------------------------------------------------------------------------------------- barrier

    def generation(self) -> pyint:
        """Give the number of the barrier that the team is at, which a thread reads before it arrives.

        Returns:
            pyint: Number of barriers that the team has passed.
        """
        return self.gen.get()

    def arrive(self) -> bool:
        """Count the arrival of the calling thread at the barrier.

        Returns:
            bool: `True` if it is the last thread to arrive.
        """
        return self.waiting.add(1) == self.parties

    def ended(self, number: pyint) -> bool:
        """Tell whether a barrier has ended.

        Args:
            number (pyint): Number of the barrier, as `generation` gave it.

        Returns:
            bool: `True` if the team has passed it.
        """
        return self.gen.get() > number

    def wait(self, number: pyint, last: bool) -> bool:
        """Wait at the barrier while the team has no task: the last thread to arrive ends it, the others sleep.

        Args:
            number (pyint): Number of the barrier.
            last (bool): The value that `arrive` gave.

        Returns:
            bool: `True` if the barrier has ended. `False` if a task has been queued, and the thread has to execute
            tasks (see `epoch` and `finish`) until the barrier ends.
        """
        spins: pyint = 0
        while True:
            event: Event = cython.cast(Event, self.event.get())  # before the checks, so a wake-up is not lost
            if self.gen.get() > number:
                return True
            if self.used.get() != 0:
                return False
            if last:
                self.release()
                return True
            spins += 1
            if spins <= _BARRIER_SPIN:  # the others are usually about to arrive: sleeping and waking up costs more
                if spins > _BARRIER_BUSY:
                    cpu_yield()
                continue
            event.wait()

    def epoch(self, number: pyint) -> Epoch:
        """Get the epoch of a barrier.

        Args:
            number (pyint): Number of the barrier.

        Returns:
            Epoch: Its state.
        """
        return _epoch_at(self, number & 1)

    def finish(self, number: pyint, epoch: Epoch) -> None:
        """End a barrier in which the threads have executed tasks, if nobody has done it already.

        Args:
            number (pyint): Number of the barrier.
            epoch (Epoch): Its epoch, with no unfinished thread.
        """
        if not epoch.done.test_and_set():
            _epoch_put(self, number & 1, Epoch.new(self.parties))  # for the barrier two numbers after this one
            self.release()
            self.sleepers.wake_all()

    def idle(  # noqa: PLR0913, PLR0917
        self,
        tid: pyint,
        number: pyint,
        epoch: Epoch,
        spins: pyint,
        active: bool,
        finished: bool,
        children: AtomicInt | None,
    ) -> pyint:
        """Wait a bit because there is no task: spin, then yield the CPU, then sleep.

        Args:
            tid (pyint): Number of the thread.
            number (pyint): Number of the barrier.
            epoch (Epoch): Epoch of the barrier.
            spins (pyint): Number of times that the thread has looked for tasks in a row.
            active (bool): Value of the wait policy: `True` spins for longer before it sleeps.
            finished (bool): Tells that the thread has counted itself as finished in the epoch.
            children (AtomicInt | None): Unfinished children of the current task of the thread.

        Returns:
            pyint: The number to give next time.
        """
        spins = self._pause(spins, active)
        if spins >= 0:
            return spins
        event: Event = self.sleepers.prepare(tid)
        # Look again after `prepare`: whoever queues a task, ends the barrier or ends the last child of the thread
        # does it first and then wakes up the sleepers
        if (
            self.gen.get() > number
            or epoch.unfinished.get() == 0
            or self._has_work(tid)
            or (not finished and (children is None or children.get() == 0))
        ):
            if self.sleepers.cancel(tid):  # a wake-up was used for a thread that does not sleep: pass it on
                self.sleepers.wake_one(tid)
            return _SPIN_ACTIVE if active else _SPIN_PASSIVE
        self.sleepers.wait(event)
        return 0

    def wait_children(self, tid: pyint, children: AtomicInt, spins: pyint, active: bool, ancestor: object) -> pyint:
        """Wait a bit because a task that waits for its children has nothing to execute: spin, yield, then sleep.

        The last child that ends wakes the thread up (see `wake`).

        Args:
            tid (pyint): Number of the thread.
            children (AtomicInt): Unfinished children of the task that waits.
            spins (pyint): Number of times that the thread has looked for tasks in a row.
            active (bool): Value of the wait policy: `True` spins for longer before it sleeps.
            ancestor (object): The task that waits.

        Returns:
            pyint: The number to give next time.
        """
        spins = self._pause(spins, active)
        if spins >= 0:
            return spins
        event: Event = self.sleepers.prepare(tid)
        # Passive: only a descendant of the waiting task is work for this thread. Active: any task is.
        if children.get() == 0 or (self._has_work(tid) if active else self._has_descendant(tid, ancestor)):
            if self.sleepers.cancel(tid):
                self.sleepers.wake_one(tid)
            return _SPIN_ACTIVE if active else _SPIN_PASSIVE
        self.sleepers.wait(event)
        return 0

    def _pause(self, spins: pyint, active: bool) -> pyint:
        """Spin, and then yield the CPU, as long as the wait policy says.

        Args:
            spins (pyint): Number of times that the thread has looked for tasks in a row.
            active (bool): Value of the wait policy: `True` spins for longer before it sleeps.

        Returns:
            pyint: The number to give next time, or -1 if the thread has to sleep.
        """
        spin: pyint = _SPIN_ACTIVE if active else _SPIN_PASSIVE
        spins += 1
        if spins <= spin:
            # A spinning thread runs no Python code: this lets a stop-the-world of the interpreter go on
            if (spins & _SAFEPOINT_MASK) == 0:
                cpu_safepoint()
            return spins
        if spins <= spin + (_YIELD_ACTIVE if active else _YIELD_PASSIVE):
            cpu_yield()
            return spins
        return -1

    def release(self) -> None:
        """End the barrier that the team is at: the threads that wait leave it and the next barrier can start."""
        self.waiting.set(0)
        self.gen.add(1)
        self._interrupt()

    def _interrupt(self) -> None:
        """Wake up the threads that wait on the event of the barrier, which look at its state and wait again."""
        new_event = Event.new()
        old_event: Event = cython.cast(Event, self.event.exchange(new_event))
        old_event.notify()

    def _has_descendant(self, tid: pyint, ancestor: object) -> bool:
        """Tell whether a thread other than the given one has a task that `steal_descendant` would take.

        Args:
            tid (pyint): Number of the thread that asks.
            ancestor (object): The task that waits.

        Returns:
            bool: `True` if the oldest task of the shared zone of some queue descends from `ancestor`.
        """
        i: pyint
        for i in range(self.parties):
            if i != tid and _q_stealable(self, i) > 0 and _q_has_descendant(self, i, ancestor):
                return True
        return False

    def _has_work(self, tid: pyint) -> bool:
        """Tell whether a thread other than the given one has a task that can be stolen.

        Args:
            tid (pyint): Number of the thread that asks.

        Returns:
            bool: `True` if some queue has tasks in its shared zone.
        """
        i: pyint
        for i in range(self.parties): # noqa: SIM110
            if i != tid and _q_stealable(self, i) > 0:
                return True
        return False
