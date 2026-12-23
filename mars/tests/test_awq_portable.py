"""AWQ portable-path end-to-end verification (Mars HTHPCC).

Converts an AWQ-quantized HF causal LM (e.g. Qwen2.5-7B-Instruct-AWQ;
CT2 Qwen2Loader detects quantization_config.quant_method == "awq") to CT2,
then runs generation on the GPU. This exercises the portable AWQ path:
DequantizeAwq (portable int4->fp16 dequant) + standard Gemm/Gemv (hcblas),
i.e. the CT2_WITHOUT_AWQ_GPU route that replaces the upstream inline-PTX
tensor-core kernels (see AGENTS.md §7 AWQ).

Checks the generation is non-degenerate (valid token ids, more than one unique
token) — a smoke gate for the restored AWQ path. Run on the Mars host through
the GPU queue, e.g.:
  ~/gpu-run.sh -g 0 -t 900 python mars/tests/test_awq_portable.py \
      --hf /path/to/Qwen2.5-7B-Instruct-AWQ --ct2 /path/to/ct2-qwen7b-awq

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf", required=True, help="AWQ HF model dir (source for conversion)")
    parser.add_argument("--ct2", required=True, help="CT2 model dir (output / cache)")
    parser.add_argument("--input-ids", type=int, nargs="+", default=[1, 2, 3],
                        help="prompt token ids")
    parser.add_argument("--max-length", type=int, default=24)
    parser.add_argument("--compute-type", default="float16")
    args = parser.parse_args()

    import ctranslate2 as ct2

    convert_if_needed(args.hf, args.ct2)

    gen = ct2.Generator(args.ct2, device="cuda", compute_type=args.compute_type)
    result = gen.generate_batch([args.input_ids], max_length=args.max_length)
    seq_ids = [list(ids) for ids in result.sequences_ids]

    ok = True
    for seq in seq_ids:
        unique = len(set(seq))
        print(f"generated {len(seq)} tokens, {unique} unique: {seq[:12]}...")
        # degenerate = empty or a single repeated token (sign of a broken dequant/gemm)
        if len(seq) == 0 or unique <= 1:
            ok = False

    if ok:
        print("AWQ_E2E_PASS: portable AWQ path produced non-degenerate generation")
        sys.exit(0)
    print("AWQ_E2E_FAIL: degenerate generation (check portable dequant + hcblas Gemm)")
    sys.exit(1)


if __name__ == "__main__":
    main()