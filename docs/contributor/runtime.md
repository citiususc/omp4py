# The Runtime

`omp4py.runtime` is what generated code calls while the program executes. This page explains how
it is organised, how **one source** becomes both the pure and the native runtime, and how the
native runtime and your compiled code are built.

```{contents}
:local:
:depth: 2
```

## How it works

### Per-thread state

Every thread owns a `TaskContext` (`tasks/context.py`), reachable through `omp_ctx()`. It holds a
stack of `Task` objects (the innermost is the one running), the thread's ICVs and its
threadprivate storage. The initial thread gets an implicit task on demand; the threads created by
a parallel region get theirs before they start.

`push` and `pop` also keep `thread_num`, the number of the thread in its team, up to date.

The identity of the current task is `omp_ctx().task.env`, the `ICVRef` of the task. It is a different
object for every task of OpenMP (the implicit task of each thread and the explicit tasks) and the same
object for the worksharing constructs, which share the `ICVRef` of the task that contains them. The locks
of the API use it as their owner, because the standard makes a task, not a thread, the owner of a lock.
`RMutex` takes no owner argument, `owner_get` gives the same owner to the API, and `lowlevel/mutex` does not
depend on `tasks/context`: the module keeps a thread-local variable (a C `thread_local` pointer when compiled) with the `env` of the task that the thread is
executing, and `TaskContext` updates it through `owner_set` whenever the current task changes (`push`, `pop`
and the creation of the context). `RMutex` keeps a reference to the `env` of the task that holds it, compares
the owners by identity (a pointer comparison when compiled) and the owner cannot be replaced by a new object
while the mutex is held. A thread with no context yet gets one the first time that a mutex needs the owner.

### Parallel regions

`tasks/parallelism.py::parallel(f, active, num_threads, proc_bind, copyin)`:

1. copies the current ICVs and computes the team size,
2. allocates a `SharedContext` (lock-free shared state for the team) and a reusable `Barrier`,
3. for threads `team_size-1 … 1` creates a new `TaskContext`, pushes a `ParallelTask`, and starts a
   `threading.Thread`,
4. runs `f` in the calling thread as thread 0 (if that is the main thread of a free-threaded 3.14 or 3.15
   interpreter, with a copy of the bytecode of its own: {ref}`runtime-main-thread-bytecode`),
5. joins the others.

There is no thread pool yet: every region creates its threads.

```{mermaid}
sequenceDiagram
    participant G as generated code
    participant P as _omp.parallel
    participant C as TaskContext (thread 0)
    participant W as worker threads
    G->>P: parallel(f, active, nthreads, bind, copyin)
    P->>C: copy ICVs, set team size
    P->>W: start threads 1..N-1 with ParallelTask
    P->>C: run f() as thread 0
    W->>W: run f()
    W-->>P: join
    P-->>G: return
```

(runtime-main-thread-bytecode)=
### The bytecode of the main thread

In the free-threaded builds of CPython 3.14 and 3.15 every thread has an index of *thread-local
bytecode* (`tlbc_index` in its thread state) and runs its own copy of the specialized bytecode of each
code object. The main thread has index 0: it runs the original bytecode, which is stored inside the code
object, while the copies of the other threads (indices 1, 2, ...) are separate allocations. When the
main thread and another thread run the same **recursive** function at the same time, the other thread is
about 1.7 times slower. What we measured, with plain `threading`:

- it happens in Windows and Linux, in 3.14 and 3.15, and not in 3.13 (it has no such copies);
- it needs the main thread: two worker threads, or a worker that creates another one, do not slow each other;
- it needs the *same code object*: a function with the same source but its own code object does not slow
  the worker, and the function object and its globals do not matter;
- it needs recursion (straight-line code, loops, and calls to a shared function are not affected);
- it is not hyper-threading or the placement of the threads, and giving the main thread another index
  removes it completely. The cause in CPython is not known.

`parallel()` therefore gives the main thread another index while it runs the region: `tlbc_set(index)`
before `_parallel_main()` and `tlbc_set(0)` in a `finally`. The frames that already exist keep the index
they started with, so changing the index between two calls is safe. It is only done when the team has more
than one thread and `tlbc_get() == 0` (the main thread: the other threads have indices of 1 or more, and
the master of a nested region is usually one of them).

The index must belong to a live thread state, because CPython only keeps the copies of those indices (it
frees the rest when the garbage collector runs). `tlbc_master()` (`lowlevel/tlbc.pxd`) is a C function with a
`static` variable: the first call creates a *dormant* thread state (`PyThreadState_New`, which no thread runs and
nobody deletes) and keeps its index, and the next calls return it. It does not create a Python thread, so nothing
appears in `threading.enumerate()`, and the copies persist from one region to the next. The numbers are given
from the lowest free one, so the threads of a region get the same indices again in the next region.

The functions `tlbc_get`, `tlbc_set` and `tlbc_master` are **only in the compiled runtime**: they are C, with
`((_PyThreadStateImpl *) tstate)->tlbc_index` from the internal header `pycore_tstate.h`, and only for
`Py_GIL_DISABLED` and `3.14 <= PY_VERSION_HEX < 3.16`; in other interpreters they return -1 or do nothing. In the
pure runtime they do nothing (an offset found with `ctypes` cannot be checked, so it was left out).

Things to keep in mind:

- It depends on an internal field of CPython. The range of versions is in `tlbc.pxd`: change it after checking a
  new one.
- `OMP4PY_TLBC_MASTER=false` turns it off. It is an implementation variable of the `Global` ICVs
  (`global_vars.tlbc_master`, read by `icvs/defaults.py` and shown by `OMP_DISPLAY_ENV=verbose`), and `parallel()`
  reads it from the ICVs of the region.
- Only the region that changed the index from 0 puts 0 back, so a nested region does not restore it.
- There is no test for it: if the C code compiles for a version, it works. Check the speed with a `parallel for` of a
  recursive function with and without `OMP4PY_TLBC_MASTER=false` when you add a version.

### Worksharing loops

The transformer emits (see {doc}`/user_guide/debugging`):

```python
bounds = _omp.for_bounds(collapse)
bounds.rs[...] = (start, stop, step, ...)         # one triple per collapsed loop
_omp.for_init(bounds, modifier, schedule_char, chunk, ordered)
while _omp.for_next_static(bounds):               # or _dynamic / _guided / _runtime
    for i in range(bounds.init, bounds.end): ...  # the user's loop over one chunk
_omp.for_end(wait)
```

- `for_init` computes the chunk size (`ceil(iterations / team_size)`, as an integer division, for `static`
  without a chunk size, `1` otherwise) in the units of the loop counter, that is, multiplied by the step of the
  loop, and registers the shared state of the team.
- `for_next_static` hands each thread its blocks by arithmetic; `for_next_dynamic` and
  `for_next_guided` take chunks from a shared atomic counter.
- `for_last` tells a thread whether it ran the last iteration (for `lastprivate`).
- `ordered_start` makes a chunk wait until no other thread can still run an earlier chunk, so the `ordered`
  blocks run in loop order. The `ordered` state keeps an array with the start of the current chunk of every
  thread. `fix_bounds` updates the entry of the thread each time it gets a chunk and wakes up the threads that
  wait, so a chunk that never executes an `ordered` block does not block the following ones.
- `sections_*` and `single_*` follow the same init/next/end pattern; `single_copy_*` implement
  `copyprivate`.

### Synchronisation

- `barrier()`: a team barrier. While waiting, threads may run queued tasks.
- `critical_lock/unlock` use one global `Mutex`; named regions use `critical_named`, which
  creates or finds a `Mutex` by name.
- `masked(thread_id)` is the test used by `master` and `masked`.

### Library routines (`runtime/api`)

The routines of the OpenMP API are grouped by what they are about, one module for each group:

| Module | Routines |
| --- | --- |
| `threadteam` | Team, nesting, schedule, cancellation and `omp_get_num_procs` |
| `tasking` | `omp_in_final`, `omp_get_max_task_priority` |
| `teamsregion` | `omp_get_num_teams`, `omp_get_team_num` (read from the ICVs `num_teams` and `team_num`, so the `teams` construct only has to set them) |
| `threadaffinity` | `omp_get_proc_bind` and the place routines |
| `lock` | The locks. The simple lock is a `Mutex` plus its owner, the nestable lock is an `RMutex`. The routines check the misuse and get the task that calls with `owner_get` of `lowlevel/mutex`; the mutexes of `lowlevel` do not check anything |
| `timing` | `omp_get_wtime` and `omp_get_wtick`, on top of `lowlevel/clock` |
| `deviceinf`, `devicemem` | Device routines: not implemented, written as comments so that they stay registered |

Each module has its `.pxd` with the `cpdef` declarations. The constants and the types of the API
(`omp_sched_*`, `omp_proc_bind_*`, `omp_lock_hint_*`) are declared in the `.pxd` and exported to the
module namespace with `globals()` when the module is compiled.

### Internal control variables (ICVs)

`runtime/icvs/icvs.py` defines the OpenMP ICVs as small classes (`Device`, `Global`,
`ImplicitTask`, `Data`), each with a `copy()` used when entering a region. `icvs/defaults.py`
reads the `OMP_*` environment variables once at import time and fills `icvs.defaults`;
`icvs/places.py` parses `OMP_PLACES`.

(runtime-two-runtimes)=
## One source, two runtimes

The runtime is written **once**, in Python, and can be used in two forms:

```{mermaid}
flowchart LR
    subgraph low["lowlevel modules"]
        L1["atomic.py / numeric.py / mutex.py"]
        L2["atomic.pyx / numeric.pyx / mutex.pyx"]
    end
    subgraph other["all other modules"]
        M1["module.py<br/>(common implementation)"]
        M2["module.pxd<br/>(C types)"]
    end
    L1 -- "pure mode" --> PURE["Pure runtime"]
    M1 -- "pure mode" --> PURE
    L2 -- "Cython" --> NAT["Native runtime"]
    M1 -- "Cython + .pxd types" --> NAT
    M2 --> NAT
```

- The **low-level modules** (`runtime/lowlevel`: atomics, mutexes, thread-local storage,
  numeric types; `clock` is a `.py` for the pure runtime and a `.pxd` with C code for the compiled
  one) have *two* implementations: a Python one (`.py`, built on `threading`) and a Cython
  one (`.pyx`, built on CPython's internal `PyMutex`/`PyEvent` and C atomics). They expose the
  same interface.
- **All the other modules** have **one** common implementation, the `.py` file.
  - In **pure mode** the `.py` file is imported as ordinary Python.
  - In the **native runtime** the same `.py` file is compiled with Cython, which uses the C
    types declared in the matching `.pxd` file.

### Keep them consistent

If you modify the runtime (which is **not recommended** unless you are working on OMP4Py
itself), the change must be valid in both worlds:

- The `.py` and the `.pxd` must agree: a function added to the `.py` needs its declaration in the
  `.pxd`, with compatible types.
- The code must be **cythonizable**: it is compiled by Cython, so use only constructs Cython
  supports and keep type declarations coherent.
- A new module is not compiled until it is added to the `extensions` list of `setup.py`:

```python
extensions: list[str] = [
    # api
    "omp4py/runtime/api/threadteam.py",
    # tasks
    "omp4py/runtime/tasks/mastersync.py",
    "omp4py/runtime/tasks/stopwatch.py",      # <- your new module
    ...
]
```

```{note}
This process applies **only to OMP4Py itself and to forks of it**. If you design an
{doc}`extension <extensions/index>` that OMP loads (devices, subparsers, modifiers), you are free
to organise and distribute it as you like: it does not have to follow this `.py` / `.pxd` /
`setup.py` scheme, and it does not need to be compiled at all.
```

### Marker comments: `BEGIN_CYTHON_*`

A runtime `.py` file is Python source and, at the same time, the input of Cython. Two pairs of
comments let a file say which parts are for which world. They are processed by `setup.py` before
Cython sees the file.

**`# BEGIN_CYTHON_IMPORTS … # END_CYTHON_IMPORTS`**: the imports inside the block are normal
Python imports in pure mode, but are rewritten as **`cimport`s** from the module's `.pxd` when
compiling:

```python
# BEGIN_CYTHON_IMPORTS
from omp4py.runtime.lowlevel.numeric import new_pyint_array, pyint, pyint_array
from omp4py.runtime.tasks.context import omp_ctx
# END_CYTHON_IMPORTS
```

becomes, for the compiler:

```python
from cython.cimports.omp4py.runtime.lowlevel.numeric import new_pyint_array, pyint, pyint_array
from cython.cimports.omp4py.runtime.tasks.context import omp_ctx
```

so Cython links directly to the C declarations in the `.pxd` files instead of calling through
Python.

**`# BEGIN_CYTHON_IGNORE … # END_CYTHON_IGNORE`**: the block is **removed** when compiling. It
holds Python-only code that would conflict with the declarations of the `.pxd`: for example
module-level annotations of names that the `.pxd` already declares.

```python
# BEGIN_CYTHON_IGNORE: conflict with pxd declarations
type omp_sched_t = pyint
omp_sched_static: omp_sched_t
# END_CYTHON_IGNORE
```

Rules: the markers must start at the beginning of a line (they cannot be inside indented code),
and the block between them must be valid Python.

## Compiling user code

`@omp(compile=True)` and `omp(pkg=..., compile=True)` use the same machinery
(`core/preprocessor/cbuild.py::cythonize`) on the *transformed* code of the user:

```{mermaid}
flowchart TB
    A["process_object(fn, opt)"] --> B["hash of the source file →<br/>cache name p&lt;hash&gt;_&lt;module&gt;_&lt;fn&gt;"]
    B --> C{"extension already<br/>in opt.cache?"}
    C -- yes --> L["load the extension"]
    C -- "no / ignore_cache" --> D["process(): transform the AST"]
    D --> E["insert: from cython.cimports.omp4py import runtime as _omp"]
    E --> F["cythonize(): unparse → temporary .py → Cython → build_ext"]
    F --> L
    L --> R["return the compiled object"]
```

- The transformed code imports the runtime as `cython.cimports.omp4py.runtime`, so compiled user
  code links against the **native runtime** (that is why the native runtime must be built first).
- The extension is stored in `Options.cache` (`OMP4PY_CACHE_DIR`), named after a SHA-256 prefix
  of the **whole source file** that defines the function (plus its module and name), so editing anything in that file triggers a rebuild.
- Cython directives set by default: `freethreading_compatible=True`, `annotation_typing=True`,
  `infer_types=True`; override with `compiler_args={"compiler_directives": {...}}`.
  With `debug=True` the annotation report is kept.
- On Windows with MSVC the build adds `/std:c11` and `/experimental:c11atomics`.
- `Cython` and `setuptools` are optional dependencies: if missing, an `ImportError` explains
  `pip install "omp4py[compile]"`.
- Without `compile`, the transformed code is written as `<cache>/<name>.py`, byte-compiled and
  executed in the original module's namespace with `_omp` set to `omp4py.runtime`.

For packages, the same transformation is applied per module by the import loaders
({doc}`loaders`).

## Pure mode

When `Options.pure` is true (`OMP4PY_PURE`), `omp4py.core` imports `core/imports/pure.py`, which:

1. inserts `PureImport` in `sys.meta_path`: for any `omp4py.runtime.*` module whose spec points to
   a compiled extension, it swaps in a source loader for the `.py` twin;
2. registers `omp4py.core.imports.cython` as `sys.modules["cython"]` (a minimal pure-Python
   stand-in for Cython's `cython` module), so the `.py` runtime can `import cython` without Cython
   installed.

This is why pure mode works even in an environment with a compiled build.

## The cache

| Location | Contents | Cleared by |
| --- | --- | --- |
| `Options.cache` (`OMP4PY_CACHE_DIR`) | Transformed function sources and compiled function extensions | `OMP4PY_IGNORE_CACHE=1`, `ignore_cache=True`, deleting the directory |
| `<package>/__omp__/` | Transformed package modules ({doc}`loaders`) | Deleting the folder |

```{tip}
While developing a transformer, set `OMP4PY_IGNORE_CACHE=1`. The cache key is only the
*source file* of the user function, not the version of the transformer.
```
