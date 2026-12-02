# File Preprocessing at Build Time

`omp(py="file.py")` is a **build-time** tool: it processes one file **before the package is created**, not while a
program runs. It is meant for the `setup.py` of a library, or any equivalent build script (a hook of your build
backend, a `Makefile`, a CI step), in the same way that `setuptools` projects call `cythonize(...)` to process their
`.pyx` files before building the distribution.

```python
# setup.py (or any script that runs before the package is built)
from pathlib import Path

from omp4py import omp

# Process every module of the package that contains directives (like cythonize(...) would).
for module in Path("mypkg").glob("*.py"):
    if module.name != "__init__.py":
        omp(py=str(module))
```

The result of each call is written inside an `__omp__` folder next to the file, and the call returns its path:

```text
mypkg/
├── __init__.py
├── kernels.py              <- your source, untouched
└── __omp__/
    └── kernels.py          <- the transformed source that omp(py="mypkg/kernels.py") wrote
```

It accepts the same arguments as the other forms ({doc}`index`): the same call decides how the library is processed
(`omp(py=..., device=..., modifiers=..., compile=...)`).

```{important}
A program that only **runs** your code does not call `omp(py=...)`. To process the modules when they are imported use
{doc}`package mode <packages>`; to process single functions use the {doc}`decorator <functions>`.
```

## Compare it with `cythonize`

| Cython | OMP4Py |
| --- | --- |
| `ext_modules=cythonize("mypkg/*.pyx")` in `setup.py` | `omp(py="mypkg/module.py")` in `setup.py` |
| Generates C/extension files before the build | Generates the transformed modules in `__omp__` before the build |

## What the generated file is

- **The transformed source** of the module: the directives are replaced by calls to the runtime, so the file can be read
  (to see what OMP4Py does with your code), tested, or handed to another tool.
- **With `compile=True`, code that is ready for Cython**: the runtime is imported with a `cimport`, and the
  `cython_import` modifier and the types of Cython are applied. You can build it yourself, or choose `compiler=None`
  to make this explicit ({doc}`/user_guide/compiled_mode`).
- The original sources stay untouched, so the library can always be reprocessed with other options
  (`ignore_cache=True`).

## Combine it with package mode

The package declares itself, so its modules are processed when a user imports them:

```python
# mypkg/__init__.py
from omp4py import omp

omp(pkg=__package__)          # or omp(pkg=__package__, compile=True)
```

What the package loader does at import time, and how it uses the `__omp__` folder, is described in
{doc}`/contributor/loaders`.

## What the package does with it

The package declares itself with `omp(pkg=...)` (above), and that is what makes its loader look in `__omp__` **first**.
The file that `omp(py=...)` writes starts with `# omp4py: api=<x.y>` and nothing else: a package that was built will not
change, so the loader does not compare it with the source or with the options, it **uses it as it is**. The dates of
the files do not matter, so it survives a copy or a `pip install`, and pip compiles `__omp__/<module>.py` as any other
file, so the bytecode is also there.

- The only thing that is checked is the **API** (`omp4py.__api_version__`, `x.y`): the file works with an OMP4Py that
  has the same `x` and an `y` that is equal or greater. If it does not, the import fails and says which API the file was
  made for. The version of OMP4Py that built the package is not required.
- Process with the options that the package should have: the options of `omp(pkg=...)` do not change a built file.
- If you edit a source after the build, process it again (or delete `__omp__`): a built file is not compared with it.
- The original `.py` files are not needed: a package shipped with only `__omp__/<module>.py` is imported too.
- A module that is **not** built is processed by the loader when it is imported, and its file has a key of the source and
  the options, so it is processed again when they change (this is what happens while you develop).
- Details in {doc}`/contributor/loaders`.
