#!/usr/bin/env python3
"""CUDA backend verification: load the Whisper tiny.en model on the GPU and
transcribe the jfk.wav reference clip with float16 and float32 compute types,
cross-checking against the CPU reference transcription.

Run on the Mars host through the GPU queue, e.g.:
  ~/gpu-run.sh -g 1 -t 900 python mars/tests/test_whisper_cuda.py

Exit code 0 = pass.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_whisper_cpu import load_wav, transcribe, PROMPT  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",
                        default=os.path.expanduser("~/ct2-mars-work/assets/tiny.en"))
    parser.add_argument("--audio",
                        default=os.path.expanduser("~/ct2-mars-work/assets/jfk.wav"))
    args = parser.parse_args()

    import ctranslate2 as ct2

    n_cuda = ct2.get_cuda_device_count()
    print(f"ctranslate2 {ct2.__version__}, cuda devices: {n_cuda}")
    assert n_cuda >= 1, "no CUDA device visible"
    print(f"cuda compute types: {ct2.get_supported_compute_types('cuda')}")

    # CPU reference (float32 for a stable comparison baseline).
    cpu_text = transcribe(args.model_dir, args.audio, "float32", device="cpu")
    print(f"[cpu/float32]     {cpu_text!r}")

    failures = []
    for compute_type in ("float16", "float32"):
        try:
            text = transcribe(args.model_dir, args.audio, compute_type,
                              device="cuda")
        except Exception as e:  # noqa: BLE001
            failures.append(f"cuda/{compute_type}: {e}")
            print(f"[cuda/{compute_type}] ERROR: {e}")
            continue
        print(f"[cuda/{compute_type}] {text!r}")
        if not text:
            failures.append(f"cuda/{compute_type}: empty transcription")
        elif text != cpu_text:
            # Numerically different backends may differ in punctuation/
            # capitalization; require substantial overlap instead of exact
            # equality.
            cw, uw = set(cpu_text.lower().split()), set(text.lower().split())
            overlap = len(cw & uw) / max(len(cw | uw), 1)
            if overlap < 0.8:
                failures.append(
                    f"cuda/{compute_type}: diverges from CPU (jaccard={overlap:.2f})")
            else:
                print(f"  (jaccard vs cpu = {overlap:.2f}, acceptable)")

    if failures:
        print("CUDA whisper test: FAIL")
        for f in failures:
            print(" -", f)
        return 1
    print("CUDA whisper test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())