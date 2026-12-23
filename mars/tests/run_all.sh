#!/bin/bash
# run_all.sh — CTranslate2 Mars validation suite (one-shot runner).
#
# Runs on the target (Mars). Device-parameterized; the CUDA test is submitted through
# the GPU queue (gpu-run.sh) per shared-machine discipline, and the machine is verified
# idle afterwards. Collects per-test logs under $CT2_LOG_DIR.
#
# Environment (defaults shown):
#   CT2_SRC        source tree                 (default: script dir ../..)
#   CT2_VENV       venv with ctranslate2       (default /home/test/venv-ct2)
#   CT2_MODEL      whisper model dir           (default ~/ct2-mars-work/assets/tiny.en)
#                  (faster-whisper format: model.bin/config.json/tokenizer.json/vocabulary.txt)
#   CT2_AUDIO      reference audio             (default ~/ct2-mars-work/assets/jfk.wav)
#   CT2_GPU_RUN    GPU queue runner            (default ~/gpu-run.sh)
#   CT2_LOG_DIR    result/log dir              (default <src>/mars/reports/results)
#   CT2_SKIP_CUDA=1                             force CPU-only
# Usage: bash run_all.sh
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${CT2_SRC:-$HERE/../..}"
VENV="${CT2_VENV:-/home/test/venv-ct2}"
PY="$VENV/bin/python"
MODEL="${CT2_MODEL:-$HOME/ct2-mars-work/assets/tiny.en}"
AUDIO="${CT2_AUDIO:-$HOME/ct2-mars-work/assets/jfk.wav}"
GPU_RUN="${CT2_GPU_RUN:-$HOME/gpu-run.sh}"
LOG_DIR="${CT2_LOG_DIR:-$SRC/mars/reports/results}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_all.log"
: > "$LOG"

# Mars SDK runtime libraries (mars extension wheels' RUNPATH points at build-machine
# paths; resolve libhtomp/libhcruntime/etc. through the target SDK — AGENTS.md §4).
export LD_LIBRARY_PATH=/opt/hpcc/lib64:/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:${LD_LIBRARY_PATH:-}

pass=0; fail=0; skip=0
run_test() {
    local name="$1"; shift
    echo "=== RUN $name: $*" | tee -a "$LOG"
    "$@" >> "$LOG" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then pass=$((pass+1)); echo "=== PASS $name" | tee -a "$LOG"
    elif [ $rc -eq 2 ]; then skip=$((skip+1)); echo "=== SKIP $name" | tee -a "$LOG"
    else fail=$((fail+1)); echo "=== FAIL $name (rc=$rc)" | tee -a "$LOG"; fi
}

[ -x "$PY" ] || { echo "ERROR: venv python not found: $PY (run mars/scripts/install_deps.sh)" >&2; exit 1; }

# 1) API surface (no GPU needed)
run_test api_surface "$PY" "$SRC/mars/tests/test_api_surface.py"

# 2) CPU whisper transcription
run_test whisper_cpu "$PY" "$SRC/mars/tests/test_whisper_cpu.py" --model-dir "$MODEL" --audio "$AUDIO"

# 3) CUDA whisper transcription (float16/float32 + CPU cross-check) via the GPU queue
if [ "${CT2_SKIP_CUDA:-0}" != "1" ] && \
   "$PY" -c "import ctranslate2,sys; sys.exit(0 if ctranslate2.get_cuda_device_count()>0 else 1)" 2>/dev/null; then
    if [ -x "$GPU_RUN" ]; then
        run_test whisper_cuda "$GPU_RUN" -g 1 -t 900 \
            "$PY" "$SRC/mars/tests/test_whisper_cuda.py" --model-dir "$MODEL" --audio "$AUDIO"
    else
        echo "=== SKIP whisper_cuda (gpu-run.sh not found at $GPU_RUN)" | tee -a "$LOG"
        skip=$((skip+1))
    fi
else
    echo "=== SKIP whisper_cuda (no CUDA device or CT2_SKIP_CUDA=1)" | tee -a "$LOG"
    skip=$((skip+1))
fi

# 4) Optional C++ test suite (built artifact; run if present)
CPP_TEST="${CT2_CPP_TEST:-$HOME/ct2-build/build/ctranslate2_test}"
if [ -x "$CPP_TEST" ]; then
    run_test cpp_suite "$CPP_TEST" --gtest_brief=1
else
    echo "=== SKIP cpp_suite (ctranslate2_test not found at $CPP_TEST; build with build_mars.sh -DBUILD_TESTS=ON)" | tee -a "$LOG"
    skip=$((skip+1))
fi

echo "=== SUMMARY pass=$pass fail=$fail skip=$skip (log: $LOG)" | tee -a "$LOG"
[ $fail -eq 0 ]