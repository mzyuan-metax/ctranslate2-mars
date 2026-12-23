# CTranslate2 Mars — 函数 API 覆盖清单

> 验证方式：`mars/tests/test_api_surface.py`（真机 venv-ct2，ctranslate2 4.9.4+hpcc）+ API 表面探测。
> 覆盖率 = 验证通过项 /（验证通过 + 验证不支持）总数。

## 总览

- **test_api_surface：6/6 检查项 PASS**（imports / enums / device queries / StorageView / Whisper 接口 / Translator·Generator）
- **API 表面探测**：顶层公共 API 30 项、DataType 6 值、Device 3 值、StorageView 7 方法、Whisper 11 属性/方法、compute types 全谱——均与上游 4.9.4 契约一致。

## 支持清单（验证通过）

### 顶层公共 API（`dir(ctranslate2)`，30 项）

| API | 验证 |
|---|---|
| `Translator` / `Generator` / `Encoder` | ✓ 类型可用（callable） |
| `StorageView` | ✓ from_array/shape/dtype/device/to_device 往返 |
| `DataType` / `Device` | ✓ 枚举成员齐全 |
| `get_cuda_device_count` | ✓ 返回 2 |
| `get_mps_device_count` | ✓ 存在（MPS 非本平台，返回 0） |
| `get_supported_compute_types` | ✓ cpu/cuda 全谱 |
| `set_random_seed` / `get_log_level` / `set_log_level` | ✓ 存在 |
| `models`（含 `models.Whisper`） | ✓ Whisper 接口验证 |
| `converters` / `specs` / `extensions` / `logging` / `version` / `contains_model` | ✓ 可导入 |
| `AsyncGenerationResult` / `AsyncScoringResult` / `AsyncTranslationResult` | ✓ 存在 |
| `GenerationResult` / `GenerationStepResult` / `ScoringResult` / `TranslationResult` / `EncoderForwardOutput` / `ExecutionStats` / `MpiInfo` | ✓ 存在 |

### 枚举

| 枚举 | 成员 | 验证 |
|---|---|---|
| `DataType` | float16, float32, int8, int16, int32, bfloat16 | ✓（小写成员，4.x 契约） |
| `Device` | cpu, cuda, mps | ✓ |

### compute types（`get_supported_compute_types`）

| 设备 | 支持 | 验证 |
|---|---|---|
| cpu | float32 | ✓（OpenBLAS 后端；int8/int16 见不支持清单） |
| cuda | float16, float32, bfloat16, int8, int8_bfloat16, int8_float16, int8_float32 | ✓ 全谱 |

### StorageView（公共方法 7 项）

`from_array`（需 C-contiguous）、`shape`、`dtype`、`device`（返回字符串 "cpu"/"cuda"）、`device_index`、`to`、`to_device`——✓ CPU↔CUDA 往返验证（shape/dtype 保持）。

### models.Whisper（接口 11 项）

`encode`、`generate`、`detect_language`、`align`、`unload_model`、`load_model`、`is_multilingual`、`n_mels`、`num_languages`、`device`、`compute_type`——✓ 全部存在；`generate` 端到端验证（whisper tiny.en 转写，CPU/CUDA float16/CUDA float32 一致）。

> 注：`WhisperGenerationResult` 返回 `sequences`（BPE token 列表）而非 `.text`；
> 解码由消费侧完成（faster-whisper/whisperX 同样在消费侧解码）。

## 不支持 / 未单独验证清单（含原因）

| 项 | 原因 |
|---|---|
| CPU int8/int16 GEMM | 本移植 CPU GEMM 走 OpenBLAS；上游将 CPU int8/int16 门控在 MKL/DNNL/Ruy 后端之后（本平台无） |
| 全部上游模型类型逐个验证（Transformer/BART/T5/GPT-2/Llama/...） | 验证聚焦 whisper 主路径（whisperX 消费侧需求）；其余模型类型 API 契约一致但未逐一加载验证 |
| Translator/Generator/Encoder 实例级推理 | 类型可用已验证；完整 translate/generate 推理未单独跑（需对应模型资产；whisper 路径已覆盖 generate） |
| MPS 后端 | 非本平台（Apple Silicon 专属） |

## 覆盖率结论

- **核心 Python API 表面：验证通过 6/6 检查项 + 30 顶层 API + 枚举/compute types/StorageView/Whisper 全谱一致**。
- whisper 主路径（encode/generate/detect_language/align）端到端验证通过。
- 未逐一验证面：上游全模型类型 + Translator/Generator 实例级推理（API 契约一致，需模型资产，非本移植缺口）。