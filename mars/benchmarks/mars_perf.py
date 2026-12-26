#!/usr/bin/env python3
"""ctranslate2-mars perf baseline (LLM decode latency/throughput on Mars GPU).

Decoder-only LLMs go through ctranslate2.Generator (Translator is the seq2seq
surface; Qwen3 assets are decoder-only -> Generator is the contract path).
"""
import statistics
import time

import ctranslate2

MODEL = "/home/test/ct2-mars-work/assets/ct2-qwen3-0.6b"
gen = ctranslate2.Generator(MODEL, device="cuda", compute_type="float16")
print("ct2", ctranslate2.__version__, "cuda devices:", ctranslate2.get_cuda_device_count())

prompt = "The capital of France is"
toks = [prompt.split()]

# single-stream latency: median per-call over n=10
lat = []
for _ in range(10):
    t0 = time.perf_counter()
    out = gen.generate_batch(toks, max_length=64, min_length=1)
    lat.append((time.perf_counter() - t0) * 1000)
n_tok = sum(len(o.sequences[0]) for o in out)
med = statistics.median(lat)
print(f"single_stream_ms_median={med:.1f} tokens={n_tok} tok_per_s={n_tok / (med / 1000):.1f}")

# batch throughput: B=8 concurrent prompts
B = 8
batch = [prompt.split() for _ in range(B)]
for _ in range(2):
    gen.generate_batch(batch, max_length=64, min_length=1)
t0 = time.perf_counter()
outs = gen.generate_batch(batch, max_length=64, min_length=1)
wall = time.perf_counter() - t0
tot = sum(len(o.sequences[0]) for o in outs)
print(f"batch{B}_wall_s={wall:.2f} tokens={tot} tok_per_s={tot / wall:.1f}")
print("CT2_PERF_OK")
