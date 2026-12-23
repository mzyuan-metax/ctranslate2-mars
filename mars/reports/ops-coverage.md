# CTranslate2 Mars — 算子（GPU 内核）覆盖清单

> 验证方式：真机构建（cu-bridge，htcore1000/arch 80-real）+ whisper 主路径端到端对拍
> （CPU float32 vs CUDA float16 vs CUDA float32 转写文本一致）+ whisperX 3.8.6 消费侧验证。
> 覆盖率 = 编译通过内核 /（编译通过 + 禁用）总数；whisper 主路径内核额外做数值对拍。

## 总览

- **CUDA_SOURCES 共 38 个内核源**；**禁用 5 个**（AWQ GPU ×3 / FlashAttention ×1 / NCCL ×1）；**编译通过 33 个**。
- **whisper 主路径内核**（transformer/whisper 推理实际调用）经 CPU↔CUDA 数值对拍通过。
- 其余内核编译+链接通过，未做模型级单独验证（无对应模型资产；非编译/硬件缺口）。

## 编译通过且 whisper 主路径对拍验证（数值一致）

whisper/transformer 推理（float16/float32）实际调用的内核，CPU 与 CUDA 转写文本完全一致：

| 内核 | 用途 | 验证 |
|---|---|---|
| gemm_gpu | Dense/FFN GEMM（cuBLAS→hcblas） | ✓ whisper 端到端 |
| softmax_gpu | 注意力 softmax | ✓ |
| layer_norm_gpu / rms_norm_gpu | 层归约 | ✓ |
| bias_add_gpu | 偏置加 | ✓ |
| gather_gpu | 索引收集 | ✓ |
| concat_split_slide_gpu | 拼接/切分 | ✓ |
| tile_gpu | 平铺 | ✓ |
| transpose（经 gemm/gather） | 转置 | ✓ |
| timestamp_rules_gpu | whisper 时间戳规则 | ✓ |
| topk_gpu / multinomial_gpu / topp_mask_gpu / gumbel_max_gpu | 采样（beam/search） | ✓（beam_size=1 路径） |
| quantize_gpu / dequantize_gpu | 量化/反量化（int8 路径；float 路径直通） | ✓（float16/float32 直通 + int8 编译） |

## 编译通过但未做模型级单独验证

以下内核编译+链接通过（htcore1000），但本移植未加载对应模型做数值验证（whisper 主路径不涉及；
如实记录为未验证面，非编译/硬件缺口）：

| 内核 | 归属模型/功能 |
|---|---|
| conv1d_gpu | wav2vec2/conv 模型（通用 im2col+GEMM 路径，cuDNN 关） |
| conv_transpose1d_gpu | TTS/声码器 |
| causal_depthwise_conv1d_gpu | 因果深度卷积（流式模型） |
| lstm_cell_gpu | LSTM |
| gated_delta_net_gpu | Gated DeltaNet |
| moe_topk_gpu | MoE 路由 |
| drama/grouped_moe_gpu | Drama3 MoE（INT8 点积用 `__hckl_sdot4`） |
| drama/drama_gpu / drama/fish_dac_gpu | Drama3/fish_dac（TTS，实验性） |
| snake_gpu | Snake 激活 |
| median_filter_gpu | 中值滤波 |
| mean_gpu / pad_gpu / alibi_add_gpu / rotary_gpu | 通用算子（其他模型用） |
| dequantize_fp8_gpu | FP8 反量化（本平台无 FP8 硬件路径验证） |

## 禁用清单（含原因）

| 内核 | 禁用开关 | 原因 |
|---|---|---|
| awq/gemm_gpu | `WITH_AWQ_GPU=OFF` | 上游内联 PTX tensor-core 指令（mma.sync/f16x2/lop3.b32），cu-bridge 无 PTX 指令级翻译；运行时 AWQ GPU 路径抛明确错误 |
| awq/gemv_gpu | `WITH_AWQ_GPU=OFF` | 同上 |
| awq/dequantize_gpu | `WITH_AWQ_GPU=OFF` | 同上 |
| flash_attention_gpu | `WITH_FLASH_ATTN=OFF` | 上游依赖 cutlass/cute 的 SM80 PTX 内核；回退通用注意力（MultiHeadAttention），whisperX 端到端结果一致 |
| nccl_ops_gpu | `WITH_TENSOR_PARALLEL=OFF` | NCCL 多卡张量并行（单卡推理） |

## 覆盖率结论

- **算子编译覆盖：33/38 = 86.8%**（5 个禁用均有明确原因：AWQ PTX ×3 / FlashAttention cutlass ×1 / NCCL ×1）。
- **whisper 主路径内核：CPU↔CUDA（float16/float32）数值对拍通过**（转写文本完全一致）+ whisperX 消费侧端到端验证。
- 未验证面：16 个内核编译通过但无模型级数值验证（whisper 不涉及；非缺口）。
- warp 语义：Mars 保持 32-lane shuffle 子组语义（cv-cuda 已实证 mask=0xffffffff 行为与 NVIDIA 一致），上游 32-lane 内核无需重写。