# Directives

A **directive** is the string given to `omp(...)` ({doc}`decorator/directive`). This page
describes every directive that OMP4Py supports. The clauses that refine them are explained in
{doc}`clauses`, and directives that can be written together (`parallel for`, `parallel
sections`, ...) in {doc}`combined_directives`.

```{note}
Every example below is a complete function: copy it into a file and run it. Only supported
directives are listed here; see {doc}`/compatibility/coverage` for the full OpenMP 4.5
status.
```

## Writing the string

The directive is a Python string literal, and it can be written in any of its forms: single, double or triple
quotes, split over several lines, concatenated (with comments between the parts) or with a line continuation.
OMP4Py keeps **the text that is written** in it: the quotes, the prefix, the comments and the line continuations are
not part of the directive, and everything else is read as it is, so the errors point at the right place of the file,
even with several lines.

The OpenMP syntax has no escape sequences, so `\t`, `\n` or `\"` are not valid in a directive (use a space, a line
break or the other kind of quotes), and an `r` before the literal changes nothing. The Python code that a directive
can have (the condition of `if`, the number of threads...) is evaluated later, with its own rules, as it is
written: `omp("parallel if(word == '\n')")` compares with a line break, and a raw string of the code is written
inside the directive: `omp("parallel if(word == r'\d')")`.

## Summary

| Directive | Purpose | Needs a block? | Section |
| --- | --- | :-: | --- |
| `parallel` | Create a team of threads that all run the block | yes | [parallel](#parallel) |
| `for` | Split the iterations of a loop among the team | yes | [for](#for) |
| `sections` / `section` | Run independent blocks on different threads | yes | [sections](#sections-and-section) |
| `single` | One thread runs the block | yes | [single](#single) |
| `master` | Only thread 0 runs the block | yes | [master and masked](#master-and-masked) |
| `masked` | Only the selected thread runs the block | yes | [master and masked](#master-and-masked) |
| `critical` | One thread at a time runs the block | yes | [critical](#critical) |
| `barrier` | The whole team waits here | no | [barrier](#barrier) |
| `ordered` | Run part of a loop iteration in loop order | yes | [ordered](#ordered) |
| `task` | Create a task that any thread of the team can execute | yes | [task](#task) |
| `taskwait` | Wait for the tasks that the current task created | no | [taskwait](#taskwait) |
| `taskyield` | Let the thread execute another task now | no | [taskyield](#taskyield) |
| `threadprivate` | A global variable with one copy per thread | no | [threadprivate](#threadprivate) |
| `declare reduction` | Define your own reduction operator | no | [declare reduction](#declare-reduction) |

Directives that need a block are written `with omp("..."):`; the others are plain statements,
`omp("...")`.

## Rules for all directives

- Write them **inside code that is being processed**: a decorated function/class or a module of a
  package in package mode ({doc}`decorator/index`).
- The block of a directive is a *structured block*: you cannot `return`, `yield`, or
  `break`/`continue` out of it.
- Variables named in clauses must **exist before** the region.

## parallel

Creates a team of threads; every thread executes the block.

```{literalinclude} ../examples/directives/parallel.py
:language: python
```

```text
hello from thread 3 of 4
hello from thread 2 of 4
hello from thread 1 of 4
hello from thread 0 of 4
```

- The team size comes from `num_threads(n)`, `omp_set_num_threads` or `OMP_NUM_THREADS`
  ({doc}`runtime_api`, {doc}`environment`).
- `if(expr)` runs the region with a single thread when `expr` is false.
- The region ends with an implicit barrier: the threads join.
- Clauses: `if`, `num_threads`, `default`, `private`, `firstprivate`, `shared`, `reduction`,
  `copyin`, `proc_bind` ({doc}`clauses`).

## for

Distributes the iterations of the loop that follows among the threads of the current team. It
must be inside a `parallel` region (or combined with it, see {doc}`combined_directives`).

```{literalinclude} ../examples/directives/for_loop.py
:language: python
```

```text
[0, 1, 4, 9, 16, 25, 36, 49]
```

Rules for the loop:

- The block holds **only** the loop, and it must be `for i in range(...)` (1, 2 or 3 arguments).
- No `else` branch, and no `break`, `return` or `yield` that belong to that loop.
- With `collapse(n)` the `n` loops must be perfectly nested and the inner `range` bounds cannot
  use the outer loop variables.
- The loop variable is private automatically.
- Ends with an implicit barrier unless you add `nowait`.

Clauses: `private`, `firstprivate`, `lastprivate`, `reduction`, `schedule`, `collapse`,
`ordered`, `nowait`.

## sections and section

Each `section` block is run once, by one of the threads.

```{literalinclude} ../examples/directives/sections.py
:language: python
```

```text
{'a': 499500, 'b': 1999000}
```

Inside `sections` only `section` blocks are allowed. Clauses of `sections`: `private`,
`firstprivate`, `lastprivate`, `reduction`, `nowait`.

## single

The block is run by exactly one thread (any of them). The others wait at the implicit barrier
unless `nowait` is used. `copyprivate(x)` copies the value computed by that thread to the
private copies of all the others.

```{literalinclude} ../examples/directives/single.py
:language: python
```

```text
['computed once', 'computed once', 'computed once', 'computed once']
```

Clauses: `private`, `firstprivate`, `copyprivate`, `nowait`.

## master and masked

`master` runs the block only on thread 0, without any implied barrier. `masked` is the newer
form and accepts `filter(thread_id)` to select another thread.

```{literalinclude} ../examples/directives/master_masked.py
:language: python
```

```text
master runs on thread 0
masked runs on thread 2
```

(The order of the two lines may vary.)

## critical

Mutual exclusion: only one thread at a time runs the block. Unnamed `critical` blocks all share
one lock; `critical(name)` blocks with the same name share a lock, and blocks with different
names do not block each other.

```{literalinclude} ../examples/directives/critical.py
:language: python
```

```text
(4000, 8000)
```

## barrier

A stand-alone directive: every thread of the team waits until all have reached it.

```{literalinclude} ../examples/directives/barrier.py
:language: python
```

```text
['phase 1', 'phase 1', 'phase 1', 'phase 2', 'phase 2', 'phase 2']
```

All "phase 1" entries precede every "phase 2" entry: nobody passes the barrier early.

## ordered

Inside a loop that has the `ordered` clause, the block runs in the sequential order of the
iterations, while the rest of the iteration still runs in parallel.

```{literalinclude} ../examples/directives/ordered.py
:language: python
```

```text
[0, 1, 4, 9, 16, 25, 36, 49]
```

## task

Creates an **explicit task**: a block of code that some thread of the team executes later, or the
creating thread executes at once (see the clauses). Tasks are the tool for work that is not a loop:
recursion, trees, lists of unknown length.

```{literalinclude} ../examples/directives/task.py
:language: python
```

```text
[0, 1, 4, 9, 16, 25, 36, 49, 64, 81]
```

The thread that reaches the construct does not wait for the task. Tasks are created by every thread
that executes the construct, so they are usually created inside `single` (or `master`), as above: one
thread creates them and the whole team executes them. The tasks that a team has created are finished at:

- a `taskwait` of the task that created them (only for its children),
- a `barrier` (all the tasks of the team), including the implicit barrier at the end of `single`,
  `for` and `parallel`.

A task can create tasks, and a task does not have to be written inside the `parallel` block: a
function that is called from the region can create tasks that join the team of the caller (as
`square_later` does). Outside any parallel region the task is executed at once by the thread that
creates it.

The classic example is the recursive Fibonacci. Each call creates two tasks, and `taskwait` makes the
results ready:

```{literalinclude} ../examples/directives/task_fib.py
:language: python
```

```text
6765
```

`a` and `b` are shared: the tasks write the values that the creator reads. `shared(a)` makes it explicit, but
the variables that the enclosing function defines are shared by default.

The clauses change how the task is created:

```{literalinclude} ../examples/directives/task_clauses.py
:language: python
```

```text
[('if(false)', True), ('final', True), ('child of a final task', True)]
```

- `if(expr)`: when `expr` is false the task is **undeferred**: the creating thread executes it at once, and
  goes on when it ends.
- `final(expr)`: when `expr` is true the task is **final**, and so are all its descendants: they are
  **included**, which means that they are executed at once by the thread that creates them, with no
  queue. `omp_in_final()` tells whether the code runs in a final task ({doc}`runtime_api`).
- `untied`, `mergeable`, `priority(n)`: hints for the scheduler. 
- `shared`, `private`, `firstprivate`, `default`: data sharing ({doc}`clauses`). A `firstprivate` variable is
  copied when the task is **created**, so the task keeps the value that it had even if the creator changes it
  afterwards. A variable that is local to the function that creates the task (the variable of a `for` loop, a
  variable that the region declares, a parameter) and that the task only reads is `firstprivate` without writing
  it, so the task has the value that the name had when the task was created, and a later assignment of the
  creator does not change it. The variables of the function that contains the `parallel` region are shared, as
  well as the ones that the task assigns ({doc}`/compatibility/differences`).
- `depend` (dependences between tasks) is not available: it raises `SyntaxError`.

The block of a task is a structured block: no `return`, `yield` or `break`/`continue` out of it.

## taskwait

A stand-alone directive: the current task waits until the tasks that it created (its **children**, not the
tasks that those created) have finished.

The thread does not sit idle meanwhile: it executes tasks. While a task waits, its thread can only
start tasks that are **descendants** of the waiting task, which is what OpenMP requires for tied tasks. The
reason is that the task that starts goes on top of the waiting one in the stack of the thread, so an
unrelated task could need a lock that the waiting task holds. The `fib` example above relies on this:
every `taskwait` is waiting for the two tasks that its own call created.

Without `taskwait`, the children are finished anyway at the next barrier of the team, but the code
that follows the `task` constructs cannot use their results before it.

## taskyield

A stand-alone directive: a **scheduling point**. The current task lets the thread execute another task, if
there is one that it is allowed to start (a descendant of the current task, as in `taskwait`), and then
goes on. It is meant for waiting loops, for example for a lock that another task holds:

```{literalinclude} ../examples/directives/taskyield.py
:language: python
```

```text
40
```

Without the `taskyield`, a task that waits for the lock would occupy its thread doing nothing. A task
that has not created any task has no descendants, so `taskyield` only lets the processor go to other
threads.

## threadprivate

Gives a **global** variable one persistent copy per thread. With the decorator, the directive is
written inside a decorated function; in {doc}`package mode <decorator/packages>` it can be at
module level.

```{literalinclude} ../examples/directives/threadprivate.py
:language: python
```

```text
thread 0 counter 100
thread 1 counter 101
thread 2 counter 102
master copy afterwards: 100
```

- Python has no declaration of a global variable apart from its assignment, so the **initial value** of every
  copy is the value that the variable has when the `threadprivate` directive runs for the first time. Each thread
  starts with a **shallow copy** of that value: a mutable value, such as a list, is not shared between threads, but
  the objects inside it are (the same as for `firstprivate`).
- Values persist between parallel regions (for the same threads).
- `copyin(x)` on `parallel` initialises each thread's copy from the master's value, instead of the initial value.
- A threadprivate variable cannot be listed in `private`, `shared`, ... clauses.

## declare reduction

Defines a **reduction operator of your own**, to use in `reduction(op: x)` clauses
({doc}`clauses`) for anything the built-in operators (`+ - * & | ^ and or max min`) do not cover: merging
lists, keeping the longest string, combining objects, `max`/`min` of custom data...

It is a stand-alone directive (no block). A declaration has three parts:

| Part | Meaning | Names you can use |
| --- | --- | --- |
| the operator name | The name you will write in `reduction(name: x)` | |
| the **combiner** | How a partial result is merged into the result | `omp_out` (the result) and `omp_in` (the partial value) |
| the **initializer** (optional) | The starting value of each thread's private copy | `omp_priv` (the private copy) and `omp_orig` (the original variable) |

### Two ways to write the combiner

The combiner can be written **inside** the parentheses, as in classic OpenMP, or **outside**, as a
clause:

```python
# combiner inside, after the type:     declare reduction(name : type : combiner)
omp("declare reduction(merge : list : omp_out += omp_in) initializer(omp_priv = [])")

# combiner outside, as a clause:       declare reduction(name : type) combiner(...)
omp("declare reduction(merge : list) combiner(omp_out += omp_in) initializer(omp_priv = [])")
```

Both are equivalent. The combiner is **a Python statement** written in terms of `omp_out` and
`omp_in`; the initializer is a statement that assigns `omp_priv`. The second form is clearer when the
combiner or the initializer are long: you can split the string over several lines.

```{literalinclude} ../examples/directives/declare_reduction.py
:language: python
```

```text
[0, 1, 2, 3, 4, 5, 6, 7]
abcd
```

How it works: every thread gets a private variable initialised by the initializer; the loop updates
that private copy; when the loop ends each private copy is merged into the original variable by
the combiner.

### Rules

- Declare the reduction **before** the directive that uses it, in the same function, or earlier in the
  same file (decorated functions of one file share their declarations; in
  {doc}`package mode <decorator/packages>` it can be written at module level).
- The **type** restricts the operator to variables with that annotation (`items: list = []`). Use
  `object` to make it available for any variable, annotated or not.
- Declaring the same name and type twice is an error: `redeclaration of 'merge' ...`.
- If you omit the initializer, each private copy starts as a **new, empty instance of the same type**
  as the variable (`type(x)()`: an empty list for a list, `0` for an int).

### Your own copy of a variable

`declare reduction` also defines how a variable is **copied** when a clause needs a copy (`firstprivate`). The
copy is a reduction with the reserved name `__new__`. By default it is an assignment for the immutable types
(`int`, `float`, `complex`, `str`, `bytes`) and a **shallow copy** for the rest, so a list of lists shares its
inner lists with the original. To change it for a type, declare `__new__` for that type:

```python
omp("declare reduction(__new__ : list : omp_out = copy.deepcopy(omp_in))")
#                      name     type   statement that makes the copy
```

The statement is the **combiner** of the declaration, with the names of the combiner: `omp_out` is the copy and
`omp_in` is the original. There is no initializer, because the copy is made from the original. The directive is
written and scoped as any other `declare reduction` (see the rules above):

```{literalinclude} ../examples/directives/declare_reduction_copy.py
:language: python
```

```text
([[0]], [[0, 1]])
```

- The declaration applies to the variables that are **annotated** with the type (`typed: list`). A variable
  without annotation uses the default copy, as `untyped` does above.
- It is used by every clause that copies a variable: `firstprivate` in `parallel`, `for`, `single`, `sections` and
  `task`.
- `omp_out = omp_in` makes `firstprivate` **share** the object instead of copying it, which is what a task needs
  when it has to write in a list of its creator.

