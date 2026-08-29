# Installation

## Prerequisites

- CMake >= 3.28
- A C++17 compiler: MSVC 2022, GCC 8+, or Clang (MinGW-w64 GCC works on Windows)
- Python 3.10 - 3.14 with `numpy` and `scipy` for the Python package

All third-party C++ dependencies are vendored in `external_libs/` - no downloads
are needed to build.

## Build the engine

```sh
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Outputs land in the repository root: the `lib_tsq07` shared library
(`.dll`/`.so`/`.dylib`) and the `tsq07` command-line trainer.

Options: `-DUSE_OPENMP=ON` (default, recommended), `-DUSE_GPU=ON` (OpenCL),
`-DUSE_CUDA=ON`, `-DBUILD_STATIC_LIB=ON`.

Windows + Ninja + MinGW example:

```powershell
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build
```

## Install the Python package

**Option A - build through pip** (compiles the engine automatically):

```sh
sh ./build-python.sh install          # Linux / macOS / Git Bash on Windows
```

**Option B - reuse a library you already built:**

```sh
sh ./build-python.sh install --precompile
```

**Option C - development mode (no packaging):** copy the built library into the
package and put the source tree on the path.

```powershell
Copy-Item lib_tsq07.dll python-package\tsq07\lib\    # plus MinGW runtime DLLs if applicable
# then add <repo>\python-package to PYTHONPATH, or drop a .pth file into site-packages
```

The loader looks for `lib_tsq07.*` in `python-package/tsq07/lib/`, `.../bin/`,
and the package parent directory.

## Verify

```sh
python -c "import tsq07, numpy as np; d = tsq07.Dataset(np.random.rand(100, 4), label=np.random.randint(0, 2, 100).astype(float)); b = tsq07.train({'objective': 'binary', 'verbose': -1}, d, num_boost_round=5); print('TSQ-07 OK', tsq07.__version__)"
```
