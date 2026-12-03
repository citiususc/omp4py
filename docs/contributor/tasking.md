# Tasking

This page explains how the **explicit tasks** (`task`, `taskwait`, `taskyield`) are scheduled at run time: how each
thread queues its tasks, how the other threads steal them, how a barrier ends when the tasks are
done, how a thread sleeps without losing a wake-up, and why `taskwait` can steal only descendants of
the task that waits.

```{contents}
:local:
:depth: 2
```

```{note}
`task`, `taskwait` and `taskyield` generate code and run. `taskgroup`, `depend` and `taskloop` are not
implemented yet.
```

## The pieces

```{mermaid}
flowchart TB
    subgraph T["tasks/"]
        S["scheduler.py<br/>spawn · taskwait · taskyield<br/>barrier_wait"]
        E["explicit.py<br/>ExplicitTask · execute<br/>finish · descends_from"]
        K["task.py<br/>Task: parent · children<br/>children_base · depth"]
    end
    subgraph W["workqueue/"]
        TM["team.py<br/>Team: queues · steal<br/>barrier · epoch"]
        Q["queue.py<br/>TaskQueue<br/>one per thread"]
        SL["sleeper.py<br/>Sleepers<br/>prepare · cancel · wait · wake"]
    end
    S --> TM
    S --> E
    E --> K
    TM --> Q
    TM --> SL
```

`workqueue` stores objects and decides who takes which one. It only asks one thing from a task: to
answer `descends_from(ancestor)`. `tasks` creates and executes the tasks, and decides what a task is
allowed to do.

| Module | Role |
| --- | --- |
| `workqueue/queue.py` | `TaskQueue`: the ring of ready tasks of **one** thread, split in a private and a shared zone. |
| `workqueue/sleeper.py` | `Sleepers`: the slots where the threads that have nothing to do sleep, and the wake-ups. |
| `workqueue/team.py` | `Team`: the queues, the choice of the victim, the barrier of the team and its *epochs*. |
| `tasks/scheduler.py` | `spawn`, `taskwait`, `taskyield` and the barrier loop (`barrier_wait`). |
| `tasks/explicit.py` | `ExplicitTask`, `execute`, `finish` and the descendant test. |

## The queue of a thread: private zone and shared zone

Every thread of a team owns a `TaskQueue`. The thread that owns it takes tasks from the **tail**
(the newest first: it keeps the data hot and limits the tasks alive). The other threads steal from the
**head** (the oldest first: they are the biggest ones, so a thief takes few tasks and spends a long
time on each).

The queue is a ring with three indices, which only grow, and two zones:

```text
        head                split                 tail
         |    shared zone      |    private zone     |
         v                     v                     v
  ... [ t1 ][ t2 ][ t3 ] [ t4 ][ t5 ][ t6 ][ t7 ] ...
        oldest  --------->                    newest
        thieves take here                     the owner pushes and pops here
```

| Zone | Who uses it | How |
| --- | --- | --- |
| Private (`split` to `tail`) | Only the owner | `push` and `pop` with **no mutex and no atomic operation**: a thread that creates tasks is not slowed down by the thieves. |
| Shared (`head` to `split`) | Thieves, and the owner when its private zone is empty | With the mutex of the queue taken. A thief that finds the mutex busy **does not wait**: it goes to another queue. |

The number of tasks of the shared zone is kept in an atomic (`_shared`), so a thread can see that a
queue has nothing to steal without taking the mutex.

### Moving the split: `_release`

The owner only touches the mutex to move `split`. It does it in two cases:

- **`push`**, when the shared zone is empty: it moves the older half of the private zone to the shared
  zone (the only task, if there is one). This is how the work becomes visible to the other threads.
- **`pop`**, when the private zone is empty: it takes back the newest task of the shared zone, if the
  thieves have not taken it.

```{mermaid}
sequenceDiagram
    participant O as Owner
    participant Q as TaskQueue
    participant T as Thief
    O->>Q: push(t1): private zone [t1]
    Note over Q: shared == 0, so _release()
    O->>Q: (mutex) split moves: t1 is shared
    O->>Q: push(t2): private zone [t2] (shared != 0: no mutex)
    T->>Q: steal(): trylock, takes the head t1
    Note over Q: shared == 0 again
    O->>Q: push(t3): _release() moves t2 to the shared zone
    O->>Q: pop(): private zone [t3] (no mutex)
```

The ring starts small and doubles when it is full, up to a maximum. When the maximum is reached `push`
returns `False` and the caller runs the task at once (see {ref}`tasking-throttling`).

## Creating a task: `spawn`

`spawn(f, undeferred, is_final, priority, untied)` creates the task and decides where it runs. The `untied` clause is
accepted and ignored: every task is tied, which the standard allows. The parameter exists so that the code
generated for the construct keeps the clause.

| Case | What `spawn` does |
| --- | --- |
| `if(false)`, a `final` parent, or a team of one thread | Executes the task at once, in this thread. |
| The queue has room | Queues the task in the queue of this thread and wakes someone up (see below). |
| The queue is full and the thread is less than `MAX_DEPTH` tasks deep | Executes the task at once (throttling). |
| The queue is full and the thread is `MAX_DEPTH` tasks deep | Raises the limit of the queue and queues the task. |

The counter of unfinished children of the parent goes up **before** the task is queued, so a
`taskwait` that runs right after cannot see a zero while the task is in the queue. When the task ends,
`finish` lowers it, and the thread that lowers it to zero wakes up the thread of the parent, which may
be sleeping in a `taskwait`.

(tasking-throttling)=
### Throttling

When the queue of a thread is full, the thread executes the new task at once, like the LLVM OpenMP
runtime does, instead of queueing it. A thread that is already `MAX_DEPTH` tasks deep (100) would grow
its stack, so it queues the task over the limit of the queue.

## The barrier: running tasks until none is left

A barrier is also where the tasks are executed. The threads of the team arrive, and while the team has
tasks they take them from their queue or steal them, until nothing runs and nothing is queued.

```{mermaid}
flowchart TB
    G["take a task: my queue,<br/>else steal a head"] --> Y{"got one?"}
    Y -- yes --> X["execute it"] --> G
    Y -- no --> Z{"all threads<br/>finished?"}
    Z -- yes --> E["end the barrier,<br/>wake everybody"]
    Z -- no --> I["spin, yield, sleep"] --> G
```

A thread is **finished** when its queue is empty and none of its own tasks is running in another thread
(the counter of children of its implicit task is zero), because a task that runs somewhere else can
still create tasks. The barrier ends when all the threads are finished. The counter of unfinished
threads is the one of the *epoch* of the barrier (`Epoch.unfinished`), the same protocol that libomp
uses. A thread that is finished and steals a task counts itself as unfinished **before** it takes the
task, and takes the count back if it takes nothing, so the barrier cannot end while a task is being
moved.

The team keeps two epochs, one for each of the two barriers that can be alive at the same time. The
number of barriers that the team has passed (`gen`) tells a thread whether the barrier that it waits at
has ended.

## Sleeping without losing a wake-up

A thread that has nothing to do first spins for a while and yields the processor (the wait policy
decides how long: `OMP_WAIT_POLICY`), and then it sleeps. Sleeping and waking up are the delicate part,
because a wake-up that arrives just before the thread sleeps must not be lost.

Each thread has a slot in `Sleepers`. The protocol is:

```{mermaid}
sequenceDiagram
    participant S as Sleeper
    participant Sl as Sleepers
    participant P as Producer
    S->>Sl: prepare: sleeping + 1, publish event
    S->>S: look again for work
    alt there is
        S->>Sl: cancel: take the event back
        Note over S,Sl: a wake-up already taken<br/>is passed on (wake_one)
    else nothing
        S->>Sl: wait(event)
    end
    P->>P: make the work visible
    P->>Sl: if sleeping > 0: take an event
    P-->>S: notify(event)
```

Two orders make it correct:

- The **sleeper** publishes its event *before* it looks again.
- The **producer** makes the work visible *before* it looks for sleepers.

So either the sleeper sees the work in its second look, or the producer sees the sleeper in the slot
(or in the counter), and wakes it. There is no interleaving where both miss each other.

| Who wakes | When | Whom |
| --- | --- | --- |
| `push` of the first task of the team | `used` goes from 0 to 1 | the threads that wait in the barrier (they have to start looking for tasks) |
| `push` of the next tasks | some thread sleeps | one sleeping thread (`wake_one`) |
| `finish` of the last child of a task | the counter of children reaches zero | the thread that runs the parent (`wake`) |
| end of the barrier (`finish`/`release`) | `epoch.unfinished == 0` | everybody (`wake_all`) |

## `taskwait`: why it can only steal descendants

`taskwait` waits for the **children** of the current task (not for all the descendants), executing
tasks meanwhile. While it waits, the thread must not start just any task. The tied-task scheduling
constraint of OpenMP (§2.9.5) says that a thread with a suspended *tied* task can only start tasks that
are descendants of it. The reason is practical: tasks nest on the stack of the thread, and the task
that waits cannot go on until the one on top of it ends. If that one needs a lock that the waiting task
holds, the program deadlocks.

```{mermaid}
flowchart TB
    R["root (implicit task)"] --> A["task A (waits)"]
    R --> B["task B (unrelated)"]
    A --> A1["A1"]
    A --> A2["A2"]
    A1 --> A11["A11"]
    classDef waits fill:#fff3cd,stroke:#997404
    classDef ok fill:#d1e7dd,stroke:#0f5132
    classDef no fill:#f8d7da,stroke:#842029
    class A waits
    class A1,A2,A11 ok
    class B no
```

If the thread waits in `A`, it can start `A1`, `A2` or `A11`, never `B`, even if `B` is the only task
left in some queue.

A thread that waits looks for work in two places, in this order, before it sleeps:

### 1. Its own queue, above a mark

The tasks that the current task created and that nobody has started are in the queue of **this**
thread (the thread that runs a task is the one that queues its children). When the first child is
created, the task records the index of the tail of the queue: `Task.children_base`. Everything at that
index or above was queued after the task started, so it was queued by the task or by tasks that run on
top of it, which are descendants. `pop_above(base)` takes the newest task only if it is above the mark:

```text
                       children_base
                            |
   ... [ x ][ y ][ z ] |    [ a1 ][ a2 ][ a3 ]
       queued before          queued by A and its
       A started              descendants: A may take these
       (not A's)
```

It costs a comparison, because the indices only grow.

### 2. The queues of the other threads, looking upwards

When there is nothing above the mark, the children of the task are running in other threads, and
those threads have tasks that are descendants of the task that waits (the children created more
tasks). Stealing them helps. The thread looks at the **head** of the shared zone of the other queues
(`steal_if`) and takes it only if it is a descendant of the waiting task.

The test goes **upwards**, from the candidate towards the waiting task, through `ExplicitTask.parent`.
Every task knows its depth (`Task.depth`: the number of tasks of OpenMP that contain it), so the loop
climbs only as many levels as the two tasks are apart, and then compares identities:

```{mermaid}
flowchart LR
    C["candidate<br/>depth 5"] -- parent --> P1["depth 4"]
    P1 -- parent --> P2["depth 3"]
    P2 --> Q{"same task as<br/>the one that waits<br/>(depth 3)?"}
    Q -- yes --> Y["descendant:<br/>steal it"]
    Q -- no --> N["leave it"]
```

Three details keep it cheap and safe:

- **Only the head is looked at.** If the oldest task is not a descendant the thief goes to the next
  queue. It never scans a queue.
- **The answer can be a wrong "no", never a wrong "yes".** When the chain goes through a task that has
  no link to its creator (a task of a worksharing construct, or the first task of a thread), the answer is
  "no". A wrong "no" only makes the thread wait, a wrong "yes" would break the constraint.
- **The mutex is held during the test**, so the task cannot be taken by someone else between the test
  and the removal. The test only reads two fields and the links of the chain, and cannot raise (the
  `try` that is in `steal_if` releases the mutex anyway, so an unexpected exception cannot leave a
  queue locked for ever).

```{mermaid}
flowchart LR
    L["while<br/>children != 0"] --> P["pop above<br/>the mark"]
    P -- none --> S["steal a<br/>descendant"]
    S -- none --> W["spin, yield,<br/>sleep"]
    W --> L
    P -- task --> X["execute it"]
    S -- task --> X
    X --> L
```

Before it sleeps, a thread looks again (see the protocol above). With the **passive** wait policy (the
default) it looks for a descendant of the waiting task (`has_descendant`), because the other tasks never
will be one. With the **active** policy it looks for any task in the shared zone of the other queues, and
it spins instead of sleeping if there is one.

## Waiting while the world is stopped

In a free-threaded Python the garbage collector stops the world: it waits until every thread has detached
its thread state or reached a safe point. A thread that waits in the compiled runtime runs no Python code,
so it reaches none, and the threads that were stopped, which have the tasks it waits for, cannot go on.
The waiting loops of `Team` call `cpu_yield` (it detaches the thread state while it yields the processor)
and, every 16 rounds of the spin, `cpu_safepoint` (it detaches and attaches at once, about 20 ns). They are
the calls that Cython writes for a `with nogil` block. A thread that sleeps in an `Event` or a `Mutex` is
detached by CPython, so the barrier needs nothing else.

## `taskyield`

`taskyield` is a task scheduling point: the current task lets the thread execute another task and goes on.
A task cannot be suspended and resumed in another thread (the tasks nest on the stack of the thread), so
the task that is executed runs on top of the current one and ends before `taskyield` returns. The same
constraint as in `taskwait` applies, and the runtime does the same thing in one turn that does not wait:

1. It takes a task from the own queue above the mark (`pop_above`).
2. If there is none, it steals a descendant of the current task from the other queues (`steal_descendant`).
3. It executes at most one task and returns. If there was none, it only yields the processor.

A task that has not created any task has no descendants, so there is nothing to look for and `taskyield`
just yields the processor. It never sleeps, so it takes no part in the wake-up protocol.
