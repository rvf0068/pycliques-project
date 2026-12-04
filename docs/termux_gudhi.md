# Building GUDHI 3.13.0 natively on Termux

GUDHI provides an optional accelerated backend for `pycombtop` simplicial homology. The ordinary `pycombtop` installation does not require it: `backend="auto"` falls back to the exact pure-Python implementation when GUDHI is unavailable.

The procedure below records a successful native build on Termux for Android/aarch64 with Python 3.14.10, Clang 21.1.8, Boost 1.92.0, NumPy 2.5.5, and GUDHI 3.13.0. Other Python minor versions may need the linker library name adjusted as shown below.

## 1. Install build prerequisites

Install the Termux packages:

```bash
pkg install clang cmake make boost boost-headers gmp python python-numpy
```

Install the Python build helpers:

```bash
python -m pip install nanobind scikit-build-core
```

The Boost headers are required; having the Boost libraries alone is not sufficient.

Download and unpack the official GUDHI 3.13.0 source release. The commands below assume the extracted source directory is `~/Python/gudhi.3.13.0`.

## 2. Configure CMake

Termux's Android linker needs the Python shared library explicitly linked into each Python extension module. Without this, extension loading can fail with an unresolved symbol such as `PyExc_ImportError`.

The linker flags below add a `DT_NEEDED` dependency on the matching Termux `libpython`:

```bash
cd ~/Python/gudhi.3.13.0

PYTHON_VERSION="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" \
  -DWITH_GUDHI_GUDHUI=OFF \
  -DWITH_GUDHI_TEST=OFF \
  -DWITH_GUDHI_UTILITIES=OFF \
  -DCMAKE_MODULE_LINKER_FLAGS="-Wl,--no-as-needed -L$PREFIX/lib -lpython${PYTHON_VERSION}"
```

The `--no-as-needed` option ensures the Python shared library remains a recorded dependency of the extension modules. If the Python shared-library naming convention changes in a future Termux release, inspect `$PREFIX/lib/libpython*.so` and adjust the `-lpython...` argument accordingly.

## 3. Build the Python extensions

```bash
cmake --build build -j2
```

The build should complete with all configured Python extension targets built. Optional GUDHI components such as CGAL-dependent functionality and documentation may be unavailable; they are not needed for the `SimplexTree` homology backend.

## 4. Install the assembled Python package

The generated CMake install scripts may retain an absolute `/usr/local/gudhi` destination for an auxiliary library, so `cmake --install --prefix` may fail on an unrooted Termux installation. Copy the assembled package directory directly instead:

```bash
SITE="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
mkdir -p "$SITE/gudhi"
cp -a build/python/gudhi/. "$SITE/gudhi/"
```

This installs the Python package and its compiled extension modules into the active Termux Python `site-packages` directory. No `PYTHONPATH` or `LD_PRELOAD` setting should be necessary after the extensions have been linked as above.

## 5. Verify GUDHI

```bash
python - <<'PY'
import gudhi

print("GUDHI version:", gudhi.__version__)
print("Location:", gudhi.__file__)

tree = gudhi.SimplexTree()
tree.insert([0, 1, 2])
tree.insert([2, 3])
tree.compute_persistence()

print("Simplices:", tree.num_simplices())
print("Betti numbers:", tree.betti_numbers())
PY
```

For this test complex, the expected output includes 9 simplices and ordinary Betti numbers `[1, 0]`.

## 6. Install and verify pycombtop

From the `pycliques-project` checkout, install the local sibling package first if it is not already installed, then install `pycombtop` normally. GUDHI is now an optional extra, so pip no longer needs to find a Termux wheel for it:

```bash
python -m pip install -e ./packages/pycliques
python -m pip install -e ./packages/pycombtop
```

Compare the automatic, explicit GUDHI, and portable backends:

```bash
python - <<'PY'
from pycombtop.homology import SimplicialComplex, simplicial_homology

complex_ = SimplicialComplex(
    base_set={0, 1, 2, 3},
    facet_set={
        frozenset({0, 1, 2}),
        frozenset({2, 3}),
    },
)

for backend in ("auto", "gudhi", "python"):
    result = simplicial_homology(complex_, backend=backend)
    print(
        f"{backend:>6}: "
        f"used={result.backend}, "
        f"Betti={result.betti_numbers}"
    )
PY
```

Expected output:

```text
  auto: used=gudhi, Betti=(0, 0, 0)
 gudhi: used=gudhi, Betti=(0, 0, 0)
python: used=python, Betti=(0, 0, 0)
```

The profile is reduced homology: the test complex is contractible, so all reduced Betti numbers vanish. The important backend check is that `auto` and `gudhi` report `gudhi`, while the explicit portable run reports `python`.
