# Runtime Routines

Besides the `omp` decorator, the `omp4py` package exports the **OpenMP runtime library
routines**. Import both at once:

```python
from omp4py import *        # omp + all the omp_* routines
```

They can be called from anywhere (inside or outside a parallel region) and behave the same in
all {doc}`execution modes <execution_modes>`. The documentation follows the OpenMP 4.5 API.

```{literalinclude} ../examples/runtime/routines.py
:language: python
```

```text
max threads: 3
inside a region? False
team size: 3 | inside a region? True
schedule(runtime) is now (2, 8)
```

```{contents}
:local:
:depth: 2
```

## Implemented routines

### Thread team

```{eval-rst}
.. autofunction:: omp4py.omp_set_num_threads
.. autofunction:: omp4py.omp_get_num_threads
.. autofunction:: omp4py.omp_get_max_threads
.. autofunction:: omp4py.omp_get_thread_num
.. autofunction:: omp4py.omp_get_num_procs
.. autofunction:: omp4py.omp_in_parallel
.. autofunction:: omp4py.omp_get_thread_limit
.. autofunction:: omp4py.omp_set_dynamic
.. autofunction:: omp4py.omp_get_dynamic
```

### Nested parallelism

```{eval-rst}
.. autofunction:: omp4py.omp_get_level
.. autofunction:: omp4py.omp_get_active_level
.. autofunction:: omp4py.omp_get_ancestor_thread_num
.. autofunction:: omp4py.omp_get_team_size
.. autofunction:: omp4py.omp_set_max_active_levels
.. autofunction:: omp4py.omp_get_max_active_levels
.. autofunction:: omp4py.omp_set_nested
.. autofunction:: omp4py.omp_get_nested
```

### Scheduling

`omp_set_schedule` and `omp_get_schedule` control the schedule used by `schedule(runtime)`.
The kind is one of the constants below (optionally combined with `omp_sched_monotonic`).

```{eval-rst}
.. autofunction:: omp4py.omp_set_schedule
.. autofunction:: omp4py.omp_get_schedule
.. autodata:: omp4py.omp_sched_static
   :no-value:
.. autodata:: omp4py.omp_sched_dynamic
   :no-value:
.. autodata:: omp4py.omp_sched_guided
   :no-value:
.. autodata:: omp4py.omp_sched_auto
   :no-value:
.. autodata:: omp4py.omp_sched_monotonic
   :no-value:
```

### Cancellation

```{eval-rst}
.. autofunction:: omp4py.omp_get_cancellation
```

### Tasks

`omp_in_final` tells whether the code runs in a final task, and `omp_get_max_task_priority` gives
the largest value that the `priority` clause accepts (`OMP_MAX_TASK_PRIORITY`, zero by default).

```{eval-rst}
.. autofunction:: omp4py.omp_in_final
.. autofunction:: omp4py.omp_get_max_task_priority
```

### Teams

`omp_get_num_teams` gives the number of teams of the current `teams` region, and `omp_get_team_num` the
number of the team of the calling thread, from 0 to `omp_get_num_teams() - 1`. Outside of a `teams`
region there is one team and its number is 0.

```{note}
The `teams` construct is not implemented yet, so a program is always in one team: `omp_get_num_teams()`
returns 1 and `omp_get_team_num()` returns 0.
```

```{eval-rst}
.. autofunction:: omp4py.omp_get_num_teams
.. autofunction:: omp4py.omp_get_team_num
```

### Thread affinity

These routines report the thread affinity policy and the places that `OMP_PROC_BIND` and `OMP_PLACES`
describe:

- `omp_get_proc_bind()` returns the policy for the next parallel regions, one of the `omp_proc_bind_*`
  constants.
- `omp_get_num_places()`, `omp_get_place_num_procs()` and `omp_get_place_proc_ids()` describe the place
  list: how many places it has and the processors of each one.
- `omp_get_place_num()` returns the number of the place of the calling thread, or `-1` if the thread
  is not bound to a place.
- `omp_get_partition_num_places()` and `omp_get_partition_place_nums()` describe the place partition of
  the innermost implicit task.

The place list comes from `OMP_PLACES`: an explicit list of places, with intervals (`{0,1},{2,3}`,
`{0:4}:4:4`), or `threads`, which has one place for each processor (`threads(n)` for at most `n` of them).
Without `OMP_PLACES` the list is empty.

```{note}
**The threads are not bound to places yet** (`proc_bind` and `OMP_PROC_BIND` are read but have no effect), so
the routines answer as the standard says for a program whose threads are not bound:

- `omp_get_proc_bind()` returns `omp_proc_bind_false`.
- `omp_get_place_num()` returns `-1`, the thread has no place.
- The place partition of a task, `omp_get_partition_num_places()` and `omp_get_partition_place_nums()`,
  is the whole place list.

The topology of the machine that `cores` and `sockets` need is not available, so these names give an empty
list of places.
```

The routines that fill an array (`omp_get_place_proc_ids` and `omp_get_partition_place_nums`) get a
sequence that the caller creates with the size that the corresponding routine gives, such as a list
or an `array.array`:

```python
ids = [0] * omp_get_place_num_procs(0)
omp_get_place_proc_ids(0, ids)
```

```{eval-rst}
.. autofunction:: omp4py.omp_get_proc_bind
.. autofunction:: omp4py.omp_get_num_places
.. autofunction:: omp4py.omp_get_place_num_procs
.. autofunction:: omp4py.omp_get_place_proc_ids
.. autofunction:: omp4py.omp_get_place_num
.. autofunction:: omp4py.omp_get_partition_num_places
.. autofunction:: omp4py.omp_get_partition_place_nums
.. autodata:: omp4py.omp_proc_bind_false
   :no-value:
.. autodata:: omp4py.omp_proc_bind_true
   :no-value:
.. autodata:: omp4py.omp_proc_bind_master
   :no-value:
.. autodata:: omp4py.omp_proc_bind_close
   :no-value:
.. autodata:: omp4py.omp_proc_bind_spread
   :no-value:
```

### Locks

A lock is an object that you create and initialize before you use it. In C the routines get the
address of the lock variable, which Python does not have, so the variable is an instance of
`omp_lock_t` (simple lock) or `omp_nest_lock_t` (nestable lock) that you pass as the argument:

```python
lock = omp_lock_t()
omp_init_lock(lock)
omp_set_lock(lock)
...                       # one thread at a time
omp_unset_lock(lock)
omp_destroy_lock(lock)
```

A **simple** lock is set by one task at a time. A **nestable** lock can be set again by the task that
owns it: it counts the times, and the other tasks can set it when it has been unset as many times as it
was set. `omp_test_nest_lock` returns the new nesting count, or zero if the lock is not available.

The `_with_hint` variants accept the hints and ignore them, which the standard allows.

#### The owner of a lock is a task

A lock belongs to the **task** that sets it, not to the thread. The tasks are the implicit task that
each thread executes in a parallel region (and the initial task), and the explicit tasks. `for`,
`sections`, `single`, `critical`, `master`... are not tasks: they are part of the task that contains
them, so they own its locks and can set its nestable locks again.

Two tasks can run in the same thread, and then the second is not the owner of what the first set. For
example, the thread that encounters a `parallel` region executes the implicit task of the region, which
is not the task that was running before the region, so it cannot set again a nestable lock that the
earlier task holds. When the region ends, the earlier task is the owner again.

The routines check what the standard leaves as non-conforming and raise `RuntimeError`:

- using a lock that is not initialized,
- unsetting a lock that the calling task has not set (also when another thread or task set it),
- setting a simple lock that the calling task already owns, which would wait for ever.

```{literalinclude} ../examples/runtime/locks.py
:language: python
```

```text
counter: 4000
timer works: True | precision under 1 ms: True
nesting count: 1 2
```

```{eval-rst}
.. autoclass:: omp4py.omp_lock_t
.. autoclass:: omp4py.omp_nest_lock_t
.. autofunction:: omp4py.omp_init_lock
.. autofunction:: omp4py.omp_init_nest_lock
.. autofunction:: omp4py.omp_init_lock_with_hint
.. autofunction:: omp4py.omp_init_nest_lock_with_hint
.. autofunction:: omp4py.omp_destroy_lock
.. autofunction:: omp4py.omp_destroy_nest_lock
.. autofunction:: omp4py.omp_set_lock
.. autofunction:: omp4py.omp_set_nest_lock
.. autofunction:: omp4py.omp_unset_lock
.. autofunction:: omp4py.omp_unset_nest_lock
.. autofunction:: omp4py.omp_test_lock
.. autofunction:: omp4py.omp_test_nest_lock
.. autodata:: omp4py.omp_lock_hint_none
   :no-value:
.. autodata:: omp4py.omp_lock_hint_uncontended
   :no-value:
.. autodata:: omp4py.omp_lock_hint_contended
   :no-value:
.. autodata:: omp4py.omp_lock_hint_nonspeculative
   :no-value:
.. autodata:: omp4py.omp_lock_hint_speculative
   :no-value:
```

### Timing

`omp_get_wtime` gives the elapsed wall clock time in seconds since some moment in the past that does
not change while the program runs, so the difference between two calls is the time that passed.
`omp_get_wtick` gives the precision of that clock. In the compiled runtime the clock is the monotonic
one of the operating system, read in C.

```python
start = omp_get_wtime()
work()
print("it took", omp_get_wtime() - start, "seconds")
```

```{eval-rst}
.. autofunction:: omp4py.omp_get_wtime
.. autofunction:: omp4py.omp_get_wtick
```

## Routines in development

The routines that need **devices** are not available yet. They are registered, commented, in the
`deviceinf` and `devicemem` modules of `omp4py/runtime/api`, ready for when devices are implemented.

```{list-table}
:header-rows: 1
:widths: 25 75

* - Group
  - Routines
* - Devices
  - `omp_set_default_device`, `omp_get_default_device`, `omp_get_num_devices`,
    `omp_is_initial_device`, `omp_get_initial_device`
* - Device memory
  - `omp_target_alloc`, `omp_target_free`, `omp_target_is_present`, `omp_target_memcpy`,
    `omp_target_memcpy_rect`, `omp_target_associate_ptr`, `omp_target_disassociate_ptr`
```
