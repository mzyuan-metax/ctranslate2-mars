#!/usr/bin/env bash
# =============================================================================
# build_mars.sh — CTranslate2 Mars HTHPCC build orchestrator (run on host)
#
# Builds libctranslate2.so (+ CLI + C++ tests) with the device toolchain and
# packs the Python wheel with the shared library bundled inside the package:
#
#   ctranslate2-<ver>+<mars-version>-cp312-cp312-linux_x86_64.whl
#
# Pipeline (all on-host, no network needed once deps are staged):
#   1. venv        offline pip install from a staged wheel dir (DEPS_DIR)
#   2. toolkit     private CUDA-compatible toolkit root (nvcc/gnu wrappers,
#                  include/lib64 symlinks, nvvm/libdevice for CMake probing)
#   3. cmake       WITH_CUDA=ON via the SDK cu-bridge CMake modules;
#                  CPU GEMM via OpenBLAS; AWQ GPU kernels disabled
#                  (inline-PTX compilation wall, see AGENTS.md)
#   4. install     cmake --install -> staging prefix
#   5. wheel       bundle libctranslate2.so + libopenblas into the package
#                  ($ORIGIN rpath), bdist_wheel
#
# Usage:
#   DEPS_DIR=~/ct2-mars-deps ./mars/scripts/build_mars.sh
#
# Env overrides (defaults shown):
#   SDK=/opt/hpcc                  SDK root
#   CUDIR=$HOME/ct2-cudir          private toolkit root (built by this script)
#   FA_CUDIR=$HOME/fa-cudir        CUDA-compatible header/library source
#   VENV=$HOME/venv-ct2            build/test venv (created if missing)
#   DEPS_DIR=$HOME/ct2-mars-deps   offline wheel dir (build tools + runtime deps)
#   BUILD_DIR=$HOME/ct2-build      build/staging/wheel output root
#   OPENBLAS_SRC=...               OpenBLAS source/build dir with cblas.h +
#                                  libopenblas.so(.0) (default: faiss build dir)
#   JOBS=8                         parallel build jobs (keep low on shared hosts)
#   PY_BASE=/opt/conda/bin/python3.12
#   MARS_VERSION=ctranslate2<ver>-hpcc<SDK>   wheel local version segment
# =============================================================================
set -euo pipefail

TREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SDK="${SDK:-/opt/hpcc}"
CUDIR="${CUDIR:-$HOME/ct2-cudir}"
FA_CUDIR="${FA_CUDIR:-$HOME/fa-cudir}"
VENV="${VENV:-$HOME/venv-ct2}"
DEPS_DIR="${DEPS_DIR:-$HOME/ct2-mars-deps}"
BUILD_DIR="${BUILD_DIR:-$HOME/ct2-build}"
INSTALL="$BUILD_DIR/install"
JOBS="${JOBS:-8}"
PY_BASE="${PY_BASE:-/opt/conda/bin/python3.12}"
OPENBLAS_SRC="${OPENBLAS_SRC:-$HOME/faiss-mars-build/openblas/src}"
MARS_VERSION="${MARS_VERSION:-ctranslate24.9.4-hpcc3.10.2.6}"

BUILD="$BUILD_DIR/build"
LOG_DIR="$BUILD_DIR/logs"
mkdir -p "$BUILD_DIR" "$LOG_DIR"

log() { echo "[build_mars] $(date '+%H:%M:%S') $*"; }

# -----------------------------------------------------------------------------
log "step 0: preflight"
[ -d "$SDK" ] || { echo "FATAL: SDK not found: $SDK"; exit 1; }
[ -x "$PY_BASE" ] || { echo "FATAL: base interpreter not found: $PY_BASE"; exit 1; }
"$PY_BASE" -c 'import sys; assert sys.version_info[:2]==(3,12), sys.version' \
  || { echo "FATAL: need Python 3.12 base interpreter"; exit 1; }
command -v g++ >/dev/null || { echo "FATAL: g++ not found"; exit 1; }
[ -f "$FA_CUDIR/bin/nvcc" ] || { echo "FATAL: CUDA-compatible toolkit not found: $FA_CUDIR"; exit 1; }
[ -f "$OPENBLAS_SRC/cblas.h" ] || { echo "FATAL: OpenBLAS headers not found: $OPENBLAS_SRC"; exit 1; }
[ -f "$OPENBLAS_SRC/libopenblas.so" ] || { echo "FATAL: OpenBLAS library not found: $OPENBLAS_SRC"; exit 1; }
g++ --version | head -1

# Toolchain environment (cu-bridge stack). CUDA_PATH locates the private
# toolkit root for the SDK CMake modules; HPCC_PATH feeds the SDK include
# directories; CT2_CUDA_ARCHITECTURES pins the single target architecture
# (the SDK CMake module would otherwise inject a multi-arch default).
export HPCC_PATH="$SDK"
export CUDA_PATH="$CUDIR"
export CT2_CUDA_ARCHITECTURES="80-real"
export PATH="$VENV/bin:$CUDIR/bin:$SDK/htgpu_llvm/bin:$SDK/bin:$PATH"
export LD_LIBRARY_PATH="$SDK/lib64:$SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"

# -----------------------------------------------------------------------------
log "step 1: venv ($VENV)"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY_BASE" -m venv "$VENV"
fi
# cmake is pinned below 4: cmake 4 dropped compatibility with the older
# cmake_minimum_required declarations used by some vendored submodules.
"$VENV/bin/pip" install --no-index --find-links "$DEPS_DIR" \
  "cmake==3.31.10" ninja "pybind11==2.13.6" "numpy>=1.26,<3" "pyyaml>=5.3,<7" pytest \
  setuptools wheel packaging > "$LOG_DIR/pip.log" 2>&1 \
  || { echo "FATAL: offline pip install failed (see $LOG_DIR/pip.log)"; tail -20 "$LOG_DIR/pip.log"; exit 1; }
"$VENV/bin/python" -c 'import pybind11, numpy, yaml; print("venv ok:", pybind11.__version__, numpy.__version__)'

# -----------------------------------------------------------------------------
log "step 2: private toolkit root ($CUDIR)"
mkdir -p "$CUDIR/bin" "$CUDIR/nvvm/libdevice"
cp -f "$FA_CUDIR/bin/nvcc" "$FA_CUDIR/bin/gnu" "$CUDIR/bin/"
ln -sfn "$FA_CUDIR/include" "$CUDIR/include"
ln -sfn "$FA_CUDIR/lib64" "$CUDIR/lib64"
"$CUDIR/bin/nvcc" --version | head -2

# -----------------------------------------------------------------------------
log "step 2b: OpenBLAS C++ compatibility headers"
# OpenBLAS common.h pulls in <stdatomic.h> when HAVE_C11 is set; compilers
# older than GCC 13 cannot parse stdatomic.h inside C++ translation units
# (_Atomic is a C-only keyword). OpenBLAS only needs C11 atomics for its own
# C sources, so build a private include directory with a copy of the headers
# where HAVE_C11 is undef'ed for C++ (falling back to the __sync-based lock
# path already present in common.h).
OB_COMPAT="$BUILD_DIR/openblas-cxx-include"
rm -rf "$OB_COMPAT"
mkdir -p "$OB_COMPAT"
cp "$OPENBLAS_SRC"/*.h "$OB_COMPAT/"
python3 - "$OB_COMPAT/common.h" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()

# 1) gcc < 13 cannot parse stdatomic.h inside C++ translation units (_Atomic
#    is a C-only keyword). OpenBLAS only needs C11 atomics for its own C
#    sources; in C++ fall back to the __sync-based lock path.
marker = "#undef ENABLE_SSE_EXCEPTION"
patch = "#ifdef __cplusplus\n#undef HAVE_C11\n#endif\n\n" + marker
if "#undef HAVE_C11" not in src:
    assert src.count(marker) == 1, "unexpected common.h layout (HAVE_C11)"
    src = src.replace(marker, patch)

# 2) The weak OpenMP fallback declarations (consumer config.h leaves
#    USE_OPENMP undefined) clash with <omp.h> in C++: gcc declares the same
#    functions with a noexcept exception specifier. C++ translation units
#    get the real declarations from <omp.h> instead.
for decl in (
    "int omp_in_parallel  (void) __attribute__ ((weak));",
    "int omp_get_num_procs(void) __attribute__ ((weak));",
):
    if decl in src:
        src = src.replace(decl, "/* CT2 C++ compat: removed; <omp.h> provides it */")

open(path, "w").write(src)
print("patched", path)
PYEOF

# -----------------------------------------------------------------------------
log "step 3: cmake configure"
SDK_INC_FLAGS="-I$SDK/include -I$SDK/include/hcr -I$SDK/include/common -I$SDK/include/hcrand -I$SDK/include/hcsolver -I$SDK/include/hcblas"
rm -rf "$BUILD"
taskset -c 0-7 nice -n 10 cmake -S "$TREE" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DWITH_MKL=OFF -DWITH_OPENBLAS=ON \
  -DOPENBLAS_INCLUDE_DIR="$OB_COMPAT" \
  -DOPENBLAS_LIBRARY="$OPENBLAS_SRC/libopenblas.so" \
  -DWITH_CUDA=ON \
  -DWITH_CUDNN=ON \
  -DCUDNN_INCLUDE_DIR="$SDK/tools/cu-bridge/include" \
  -DCUDNN_LIBRARIES="$SDK/lib/libhcdnn.so" \
  -DWITH_FLASH_ATTN=OFF \
  -DWITH_TENSOR_PARALLEL=OFF \
  -DWITH_HIP=OFF -DWITH_MPS=OFF -DWITH_RUY=OFF -DWITH_DNNL=OFF -DWITH_ACCELERATE=OFF \
  -DWITH_AWQ_GPU=OFF \
  -DBUILD_CLI=ON -DBUILD_TESTS=ON -DBUILD_SHARED_LIBS=ON \
  -DENABLE_CPU_DISPATCH=ON \
  -DOPENMP_RUNTIME=COMP \
  -DCMAKE_INSTALL_PREFIX="$INSTALL" \
  -DCMAKE_MODULE_PATH="$SDK/tools/cu-bridge/cmake_module/hpcc" \
  -DCUDA_TOOLKIT_ROOT_DIR="$CUDIR" \
  -DCMAKE_CUDA_ARCHITECTURES=80-real \
  -DCMAKE_CUDA_FLAGS="-std=c++17 -Xcompiler=-fPIC" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCT2_CUBLAS_LIBRARY="$SDK/lib/libhcblas.so" \
  -DCT2_SDK_INCLUDE_DIR="$SDK/include" \
  -DCMAKE_C_FLAGS="$SDK_INC_FLAGS" \
  -DCMAKE_CXX_FLAGS="$SDK_INC_FLAGS" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$SDK/lib -Wl,--no-as-needed -lruntime_cu -lhccompiler -lhpcc_mathlib_host -Wl,-rpath,$SDK/lib -Wl,-rpath,$SDK/lib64 -Wl,-rpath,$OPENBLAS_SRC" \
  -DCMAKE_BUILD_RPATH='$ORIGIN' \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  2>&1 | tee "$LOG_DIR/cmake_configure.log"

log "step 4: cmake build (-j $JOBS)"
taskset -c 0-7 nice -n 10 cmake --build "$BUILD" -- -j "$JOBS" \
  2>&1 | tee "$LOG_DIR/cmake_build.log"

log "step 5: cmake install"
cmake --install "$BUILD" > "$LOG_DIR/cmake_install.log" 2>&1
ls -la "$INSTALL/lib/" | head

# -----------------------------------------------------------------------------
log "step 6: python wheel"
cd "$TREE/python"
# Bundle the shared libraries into the package directory (picked up through
# the CT2_BUNDLE_LIBRARY-gated package_data in setup.py).
# libctranslate2 must be bundled under its SONAME (libctranslate2.so.4): _ext.so
# records DT_NEEDED=libctranslate2.so.4, so the unversioned name would not be
# resolved from $ORIGIN on machines without the build tree (the RPATH build-dir
# fallback would mask this locally but break a clean install).
cp -L "$INSTALL/lib/libctranslate2.so" ctranslate2/libctranslate2.so.4
if [ -e "$OPENBLAS_SRC/libopenblas.so.0" ]; then
  cp -L "$OPENBLAS_SRC/libopenblas.so.0" ctranslate2/libopenblas.so.0
fi
CT2_BUNDLE_LIBRARY=1 \
CT2_MARS_VERSION="$MARS_VERSION" \
CTRTANSLATE2_ROOT="$INSTALL" \
  "$VENV/bin/python" setup.py bdist_wheel > "$LOG_DIR/wheel.log" 2>&1 \
  || { echo "FATAL: wheel build failed (see $LOG_DIR/wheel.log)"; tail -30 "$LOG_DIR/wheel.log"; exit 1; }
# Do not leave the bundled copies inside the source tree.
rm -f ctranslate2/libctranslate2.so.4 ctranslate2/libopenblas.so.0

mkdir -p "$BUILD_DIR/dist"
cp -f dist/ctranslate2-*.whl "$BUILD_DIR/dist/"
cd "$BUILD_DIR/dist"
sha256sum ctranslate2-*.whl | tee "$BUILD_DIR/dist/WHEEL.sha256"
log "done: $(ls -la "$BUILD_DIR/dist"/ctranslate2-*.whl)"