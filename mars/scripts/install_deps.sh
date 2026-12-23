#!/bin/bash
# install_deps.sh — offline dependency install for CTranslate2 on the Mars HTHPCC target.
#
# Runs ON THE TARGET (air-gapped). Everything comes from a local wheel dir; no network.
# CTranslate2 is a C++/Python project: its deps are build tools + runtime libs. The full
# build (libctranslate2.so + wheel) is `mars/scripts/build_mars.sh`; this script sets up
# the build/test venv offline (the same step build_mars.sh performs internally, exposed
# standalone per mars-hpcc-github §6A.6).
#
# Usage:
#   bash install_deps.sh [VENV_DIR] [DEPS_DIR]
# Defaults:
#   VENV_DIR   /home/test/venv-ct2
#   DEPS_DIR   /home/test/ct2-mars-deps    (offline build wheels)
#   PY312      /opt/conda/bin/python3.12
#
# DEPS_DIR must contain (offline): cmake==3.31.10, ninja, pybind11==2.13.6, numpy,
# pyyaml, pytest, setuptools, wheel, packaging.
set -eu

VENV="${1:-/home/test/venv-ct2}"
DEPS="${2:-$HOME/ct2-mars-deps}"
PY312="${PY312:-/opt/conda/bin/python3.12}"

[ -d "$DEPS" ] || { echo "ERROR: deps dir not found: $DEPS" >&2; exit 1; }
[ -x "$PY312" ] || { echo "ERROR: python3.12 not found: $PY312" >&2; exit 1; }

echo "[1/2] venv: $VENV"
[ -x "$VENV/bin/python" ] || "$PY312" -m venv "$VENV"

# cmake is pinned below 4: cmake 4 dropped compatibility with the older
# cmake_minimum_required declarations used by some vendored submodules (AGENTS.md §5.1).
# NOTE: no pip upgrade — the target is air-gapped; any index access would hang.
echo "[2/2] offline build+runtime deps from $DEPS"
"$VENV/bin/pip" install --no-index --find-links "$DEPS" \
  "cmake==3.31.10" ninja "pybind11==2.13.6" "numpy>=1.26,<3" "pyyaml>=5.3,<7" pytest \
  setuptools wheel packaging

"$VENV/bin/python" -c 'import pybind11, numpy, yaml; print("venv ok: pybind11", pybind11.__version__, "| numpy", numpy.__version__)'
echo "done. Build next:  DEPS_DIR=$DEPS bash mars/scripts/build_mars.sh"