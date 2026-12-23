"""A2 tensor-parallel dual-GPU verification (Mars HTHPCC).

Converts a TP-aware HF causal LM (e.g. Qwen2.5-0.5B-Instruct, Qwen2ForCausalLM)
to CT2, then runs the SAME generation on 1 GPU vs 2-GPU tensor_parallel and
asserts the emitted token ids match — verifying the nccl->hccl tensor-parallel
path produces numerically equivalent results to single-GPU inference.

Requires a TP-aware model (whisper is NOT TP-aware). Run on the Mars host
through the GPU queue (2 GPUs), e.g.:
  ~/gpu-run.sh -g 0,1 -t 900 python mars/tests/test_tp_dual_gpu.py \
      --hf /path/to/Qwen2.5-0.5B-Instruct --ct2 /path/to/ct2-qwen0.5b

Exit code 0 = pass.
"""

import argparse
import os
import subprocess
import sys


def convert_if_needed(hf_dir, ct2_dir):
    if os.path.exists(os.path.join(ct2_dir, "model.bin")):
        return
    os.makedirs(ct2_dir, exist_ok=True)
    subprocess.check_call(
        ["ct2-transformers-converter", "--model_path", hf_dir,
         "--output_dir", ct2_dir, "--force"])


def generate(generator, input_ids, max_length):
    result = generator.generate_batch([input_ids], max_length=max_length)
    return [list(ids) for ids in result.sequences_ids]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf", required=True, help="HF model dir (source for conversion)")
    parser.add_argument("--ct2", required=True, help="CT2 model dir (output / cache)")
    parser.add_argument("--input-ids", type=int, nargs="+", default=[1, 2, 3],
                        help="prompt token ids (same input to both paths)")
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--compute-type", default="float16")
    args = parser.parse_args()

    import ctranslate2 as ct2

    convert_if_needed(args.hf, args.ct2)

    # Single-GPU baseline (device 0).
    g_single = ct2.Generator(args.ct2, device="cuda", compute_type=args.compute_type)
    out_single = generate(g_single, args.input_ids, args.max_length)

    # Dual-GPU tensor parallel (devices 0+1).
    g_tp = ct2.Generator(args.ct2, device="cuda", compute_type=args.compute_type,
                         tensor_parallel=True, device_index=[0, 1])
    out_tp = generate(g_tp, args.input_ids, args.max_length)

    print("single-gpu sequences_ids:", out_single)
    print("tp(2 gpu)  sequences_ids:", out_tp)

    if out_single == out_tp:
        print("TP_DUAL_GPU_PASS: tensor_parallel output matches single-GPU")
        sys.exit(0)
    print("TP_DUAL_GPU_FAIL: tensor_parallel output diverges from single-GPU")
    sys.exit(1)


if __name__ == "__main__":
    main()