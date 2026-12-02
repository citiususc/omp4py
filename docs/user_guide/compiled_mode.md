# Compiled Mode

The compiled modes translate your code to C with [Cython](https://cython.org/) and build a
native extension. This page explains what is compiled, how to get real speedups, and how to
check that the generated code is efficient.

```{contents}
:local:
:depth: 2
```

## Requirements

```bash
pip install "omp4py[compile] @ git+https://github.com/citiususc/omp4py.git"
```

You also need a C compiler (GCC or Clang on Linux/macOS, MSVC on Windows) and the native
OMP4Py runtime: compiled user code links directly against it.

## Two ways to compile

### Compiling a function (or class)

```python
from omp4py import omp

@omp(compile=True)
def pi(n):
    w = 1.0 / n
    total = 0.0
    with omp("parallel for reduction(+:total) firstprivate(w)"):
        for i in range(n):
            x = (i + 0.5) * w
            total += 4.0 / (1.0 + x * x)
    return total * w
```

The decorated object is processed at definition time and **only that function** is compiled into
its own extension module, which is cached. Everything else it uses (other functions of your
module, global variables, imported modules) stays Python: the compiled function reaches them as
Python objects, so each use goes through the interpreter and the optimisation is **limited**.

```{mermaid}
flowchart LR
    subgraph py["Your module (Python)"]
        G["globals, imports,<br/>other functions"]
        F["pi(...)  <- compiled"]
    end
    F -- "Python calls /<br/>object access" --> G
```

### Compiling a module (or a whole package)

```python
# mypkg/__init__.py
from omp4py import omp

omp(pkg=__package__, compile=True)
```

In {doc}`package mode <decorator/packages>` each **module** is compiled as a whole. Cython sees
your functions, constants and globals together, so calls between compiled functions and access
to module-level data can be optimised. This is **much more efficient** than compiling isolated
functions and is the recommended way to compile applications and libraries.

| | Function level | Module level |
| --- | --- | --- |
| Written with | `@omp(compile=True)` | `omp(pkg=__package__, compile=True)` |
| What is compiled | The decorated function | Every module of the package |
| Calls to your other functions | Python calls | Can be optimised by Cython |
| Optimisation | Limited | Much more |
| Decorators needed | Yes | No |

The first run pays the compilation cost; later runs reuse the compiled result. Function
extensions are stored in the cache directory (`OMP4PY_CACHE_DIR`); module extensions are placed in
the package's `__omp__` folder ({doc}`decorator/files`).

## Types matter

By default Cython does not know what your variables are, so it treats them as generic Python
objects. Every operation then keeps the overhead of the dynamic type system: reference counting
and boxed numbers. The code is native, but it behaves almost like interpreted code.

Annotate numeric variables with `int` and `float` and Cython can use native C arithmetic:

```python
@omp(compile=True)
def pi(n: int) -> float:
    w: float = 1.0 / n
    total: float = 0.0
    with omp("parallel for reduction(+:total) firstprivate(w)"):
        for i in range(n):
            x: float = (i + 0.5) * w
            total += 4.0 / (1.0 + x * x)
    return total * w
```

In the benchmarks of the OMP4Py paper, compiled mode without annotations was on average about
2.5× faster than pure mode with 32 threads, and with explicit native types it was on average
almost three orders of magnitude faster (785×), with the best scalability. The annotations are
what turns "native code" into "fast native code".

Guidelines:

- Annotate the variables that appear in the hot loop: accumulators, intermediates, bounds.
- Keep types consistent: a variable annotated `float` should not receive other types.
- Types only help code that works with numbers. For code that manipulates strings,
  dictionaries or other objects, compilation helps less (the work is done by Python objects).

## Functions that call each other: `cython.ccall`

Each decorated function is compiled as a module of its own, so when one calls another (a recursive helper, a function
that every thread runs many times) the call is a **call to Python**: the name is looked up in the module and the call
counts references on the function object, which all the threads share. With several threads those counts compete for the
same memory, so the helper gets slower with every thread added. In a recursive Fibonacci that works below a size, the
sequential recursion was about 30 times slower with one thread, and 5 times slower with eight than with one.

Declare the helper as a C function with `cython.ccall` and the calls are plain C calls, even between the helper and itself.
`@omp` has to stay the innermost decorator, and `exceptval(check=False)` says that it does not raise, so the call has no
checks:

```python
import cython

@cython.ccall
@cython.exceptval(check=False)
@omp(compile=True, modifiers={"cython_import": True})
def fib(n: cython.int) -> cython.longlong:
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
```

The `cython_import` modifier (next section) is what gives the compiled module its `import cython`: the module has only
the function, so without it `cython.int` or `cython.ccall` would not be defined there. If you use `cython` and not C
functions of a library, write `modifiers_args={"cython_import": ["cython"]}`.

The function can still be called from Python. Use it for the small, hot functions that the compiled code calls many times.

Passing a `memoryview` (a NumPy array typed as `double[:]`) to a function that is called again and again, as a recursive
sort does, also costs: each call counts a reference on a shared object, so with several threads the calls compete. A loop
with its own stack inside one function, or a recursion that works on a global array, does not have the problem (a
quicksort leaf sort went from 181 to 50 ms with one thread, and scales 4.6x instead of not at all).

## Calling C functions: the `cython_import` modifier

The module that Cython compiles has only your function: the `import math` at the top of your file is not in it, so
`math.sin(x)` stays a call to a Python function, and with many threads the calls compete for the `math` module. Cython can
call the C function instead if the module is *cimported* from the C library, but a `cimport` is only allowed at the top of
a module, and in a decorated function you cannot write it there.

The `cython_import` modifier writes it for you. It puts the Python spelling of the `cimport`
(`import cython.cimports.libc.math as math`) at the top of the module for every package that you choose, and moves there
the `import` statements of those packages that are inside the function. It does not check how the names are used: a
local variable called `math` is your responsibility:

```python
import math

@omp(compile=True, modifiers={"cython_import": True})
def waves(n: int) -> float:
    total: float = 0.0
    with omp("parallel for reduction(+:total)"):
        for i in range(n):
            x: float = i * 0.001
            total += math.sin(x) * math.cos(x)     # C functions, not calls to Python
    return total
```

Without a list it uses `cython` (an `import`, because it is how Cython is spelled) and `math` (a `cimport` of `libc.math`). To choose the packages give `modifiers_args`, as a list of `cimport`
paths: the name that your code uses is the last part of the path, or the one that you write after an `as`:

```python
@omp(compile=True, modifiers={"cython_import": True},
     modifiers_args={"cython_import": ["libc.math", "libc.stdlib as std"]})
def f(x): ...
```

Only what the C library has is in the `cimport`: `math.sin`, `math.sqrt`, `math.fabs`... exist, and `math.pi` does not
(it is `M_PI`). The modifier changes the code into what Cython needs, so enable it only for code that is compiled (with
`compile=True`, or by you). In the molecular dynamics benchmark, this makes the force loop about 2.7 times faster with
one thread.

### If you compile the module yourself

With `compile=True` OMP4Py writes the `cimport` of its own runtime in the code it generates (`import
cython.cimports.omp4py.runtime as _omp`), so the calls to the runtime are C calls. If you only ask OMP4Py to transform the
code and then compile the result with Cython yourself, enable `cython_import`: it also writes that `cimport`, and if your
code imports the runtime (`from omp4py import runtime`, `from omp4py.runtime import barrier`) it changes the import into
the `cimport`. The `cimport`s go after the docstring and the `from __future__` imports of the module.

## Check that the code is efficient: the HTML report

Cython can produce an **annotated HTML report** that shows, line by line, how much
interaction with Python each line has. Activate it with `debug=True`:

```python
@omp(compile=True, debug=True)
def pi(n: int) -> float: ...
```

For a compiled function the report is written next to its extension, in the cache directory,
with the same name and an `.html` extension (for a package, in the `__omp__` folder). Open it in a
browser:

- **White lines** are pure C: what you want in the hot loop.
- **Yellow lines** interact with the Python C-API; the darker, the more. Click a line to see the
  C code generated for it.

If the loop of your kernel is yellow, add type annotations or simplify the expression until it
becomes white. The report also helps you see what the OMP4Py transformation generated
({doc}`debugging`).

## Compiler options

`compiler_args` is handed to `cythonize`. By default OMP4Py sets `annotation_typing=True`, `infer_types=True` and
`freethreading_compatible=True`; you can add other directives.

For loops over arrays and integer arithmetic, the useful ones turn off the checks that C does not have: no check of the
indexes (`boundscheck`, `wraparound`) and no check of the divisions (`cdivision`, which also makes `%` and `//` behave as
in C). In the benchmarks of the repository the gain is from nothing to about 40 %, and a wrong index becomes a crash
instead of an `IndexError`, so use them when the code is already correct:

```python
@omp(compile=True,
     compiler_args={"compiler_directives": {"boundscheck": False, "wraparound": False, "cdivision": True}})
def kernel(a: "cython.double[:]", n: int): ...
```

## Another compiler, or none: the `compiler` option

`compiler` says what builds the extension when `compile=True`.

- `"cython"` (the default) uses Cython.
- A string like `"package.subpackage:function"`, the syntax of the entry points of Python, calls that function **instead
  of Cython**. It is imported and called as `function(name, output, module, opt, inplace)`: `module` is the transformed
  `ast.Module` (or the path of its source file), `output` the directory where the extension has to be left, `opt` the
  options, and it returns the path of the extension. The code it gets is plain Python (no `cimport`s and no `cython`
  types), because only Cython understands them.
- `None` makes the whole system behave **as if the code were going to be compiled** (the same transformation, with the
  `cimport`s for Cython and the `cython` types), but it calls no function and builds nothing. It is for generating the
  code and compiling it somewhere else. A decorated function is left as it is, and a package whose modules are imported
  this way raises `ImportError` (the transformed files are in its `__omp__` folder).

```python
omp(pkg=__package__, compile=True, compiler="mybuild.backend:compile_module")
omp(pkg=__package__, compile=True, compiler=None)
```

## Limits to keep in mind

- Compiled code cannot be inspected with a Python debugger line by line; use {doc}`pure mode
  <execution_modes>` to debug and compile when the logic is right.
- Use the same Python (and free-threaded or not) to build and to run.
- A compiled extension is built for one platform and one Python version.
