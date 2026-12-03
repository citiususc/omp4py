cimport cython
from cpython.list cimport PyList_GET_ITEM, PyList_SET_ITEM
from cpython.object cimport PyObject
from cpython.ref cimport Py_INCREF, Py_XDECREF

from omp4py.runtime.lowlevel.atomic cimport AtomicFlag, AtomicInt, AtomicObject
from omp4py.runtime.lowlevel.mutex cimport Event
from omp4py.runtime.lowlevel.numeric cimport pyint
from omp4py.runtime.workqueue.queue cimport TaskQueue
from omp4py.runtime.workqueue.rng cimport Rng
from omp4py.runtime.workqueue.sleeper cimport Sleepers

cdef pyint _INITIAL_SIZE
cdef pyint _MIN_MAXIMUM
cdef pyint _PER_THREAD_MAXIMUM


@cython.final
cdef class Epoch:
    cdef AtomicInt unfinished
    cdef AtomicFlag done

    @staticmethod
    cdef Epoch new(pyint parties)


cdef pyint _SPIN_PASSIVE
cdef pyint _YIELD_PASSIVE
cdef pyint _SPIN_ACTIVE
cdef pyint _YIELD_ACTIVE
cdef pyint _SAFEPOINT_MASK


@cython.final
cdef class Team:
    cdef pyint parties
    cdef list[TaskQueue] queues
    cdef Rng rng
    cdef Sleepers sleepers
    cdef AtomicInt used
    cdef list[Epoch] epochs
    cdef pyint maximum
    cdef AtomicInt waiting
    cdef AtomicInt gen
    cdef AtomicObject event

    @staticmethod
    cdef Team new(pyint parties)

    cdef bint push(self, pyint tid, object task) except -1

    cdef void grow(self, pyint tid)

    cdef object pop(self, pyint tid)

    cdef object pop_above(self, pyint tid, pyint base)

    cdef pyint tail(self, pyint tid) noexcept

    cdef object steal(self, pyint tid, Epoch epoch, bint finished)

    cdef object steal_descendant(self, pyint tid, object ancestor)

    cdef void wake(self, pyint tid)

    cdef pyint generation(self) noexcept

    cdef bint arrive(self) noexcept

    cdef bint ended(self, pyint number) noexcept

    cdef bint wait(self, pyint number, bint last)

    cdef Epoch epoch(self, pyint number)

    cdef void finish(self, pyint number, Epoch epoch)

    cdef pyint idle(self, pyint tid, pyint number, Epoch epoch, pyint spins, bint active, bint finished, AtomicInt children)

    cdef pyint wait_children(self, pyint tid, AtomicInt children, pyint spins, bint active, object ancestor)

    cdef pyint _pause(self, pyint spins, bint active) noexcept

    cdef void release(self)

    cdef void _interrupt(self)

    cdef bint _has_work(self, pyint tid)

    cdef bint _has_descendant(self, pyint tid, object ancestor) except -1


# Fast versions of team.queues[i].method(...): the item is used with no reference counting and no type check.
cdef inline bint _q_push(Team team, pyint i, object task) except -1:
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).push(task)


cdef inline object _q_pop(Team team, pyint i):
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).pop()


cdef inline object _q_pop_above(Team team, pyint i, pyint base):
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).pop_above(base)


cdef inline pyint _q_tail(Team team, pyint i) noexcept:
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).tail()


cdef inline object _q_steal_if(Team team, pyint i, object ancestor):
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).steal_if(ancestor)


cdef inline object _q_steal(Team team, pyint i):
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).steal()


cdef inline bint _q_has_descendant(Team team, pyint i, object ancestor) except -1:
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).has_descendant(ancestor)


cdef inline pyint _q_stealable(Team team, pyint i) noexcept:
    return (<TaskQueue> PyList_GET_ITEM(team.queues, i)).stealable()


cdef inline void _q_raise_limit(Team team, pyint i) noexcept:
    (<TaskQueue> PyList_GET_ITEM(team.queues, i)).raise_limit()


cdef inline Epoch _epoch_at(Team team, pyint i):
    return <Epoch> PyList_GET_ITEM(team.epochs, i)


cdef inline void _epoch_put(Team team, pyint i, Epoch epoch) noexcept:
    # Fast version of team.epochs[i] = epoch, which does not look at the type of the item
    cdef PyObject* old = PyList_GET_ITEM(team.epochs, i)
    Py_INCREF(epoch)
    PyList_SET_ITEM(team.epochs, i, epoch)
    Py_XDECREF(old)
