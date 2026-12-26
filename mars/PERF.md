# PERF — ctranslate2-mars 性能台账（2026-12-26 优化轮 #20）

> 方法：`mars/benchmarks/mars_perf.py`（decoder-only LLM 走 `ctranslate2.Generator`
> 契约路径——Translator 为 seq2seq 面；Qwen3-0.6B fp16 资产，GPU0 pin，
> compute_type=float16 greedy）。单流中位 n=10 + batch8 吞吐。
> 复现：`CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，Qwen3-0.6B fp16，max_length=64）

| 面 | 结果 |
|---|---|
| 单流 decode 中位时延 | **590.8 ms / 65 token = 110.0 tok/s** |
| batch8 吞吐 | wall 0.67 s / 520 token = **778.7 tok/s** |

## 解读与优化结论

1. **单流 110 tok/s @ 0.6B fp16**：C++ 引擎无 Python 逐 token 开销——decode 面健康；
   与 sglang serve 面（182.5 ms/请求含服务编排，triton 内核栈）口径不同栈不直接对照。
2. **batch8 = 7.1× 单流吞吐**（778.7 vs 110 tok/s）——批处理扩展性兑现（0.6B 小模型
   批面受权重读取共享收益主导）。
3. API 口径入档：decoder-only = `Generator`（`generate_batch(start_tokens: list[list[str]])`
   字符串序列口径；`Translator` 构造对 decoder-only 资产抛 seq2seq 错——契约面分列）。
4. FA2 禁用（WITH_FLASH_ATTN=OFF，四后端定界在 AGENTS §7）——注意力回退通用路径，
   本基线即回退口径下的 decode 面。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
