# CTranslate2 Mars — 命令行（CLI）覆盖清单

> CTranslate2 的命令行面 = 模型转换工具（console_scripts，把 HF/fairseq/Marian/OpenNMT 等
> 源模型转为 CT2 格式）+ `ct2-translator`（推理 CLI）。
> 验证方式：console_scripts 随 wheel 安装（`pip show` / `which`）+ `ct2-translator` 构建产出确认。

## 总览

- **转换 CLI 8 个**（console_scripts，随 wheel 安装）+ **`ct2-translator` 1 个**（cmake BUILD_CLI=ON 构建产出）。
- 转换 CLI 为纯 Python（源模型 → CT2 格式，依赖 torch/transformers 等）；本移植验证聚焦
  whisper 推理（用预转换的 tiny.en model.bin），转换 CLI 未逐一做模型转换验证（如实记录）。

## 支持清单（安装可用）

### 模型转换 CLI（console_scripts，8 个）

| CLI | 源格式 | 安装 | 转换验证 |
|---|---|---|---|
| `ct2-transformers-converter` | HuggingFace transformers | ✓ | 未单独验证（需 HF 源模型） |
| `ct2-fairseq-converter` | fairseq | ✓ | 未单独验证 |
| `ct2-marian-converter` | Marian | ✓ | 未单独验证 |
| `ct2-opennmt-py-converter` | OpenNMT-py | ✓ | 未单独验证 |
| `ct2-opennmt-tf-converter` | OpenNMT-tf | ✓ | 未单独验证 |
| `ct2-opus-mt-converter` | Opus-MT | ✓ | 未单独验证 |
| `ct2-openai-gpt2-converter` | OpenAI GPT-2 | ✓ | 未单独验证 |
| `ct2-eole-converter` | EOLE | ✓ | 未单独验证 |

### 推理 CLI

| CLI | 用途 | 构建 | 验证 |
|---|---|---|---|
| `ct2-translator` | 批量翻译推理 | ✓（BUILD_CLI=ON，产出确认） | 未单独跑（需翻译模型资产；whisper 路径经 Python API 验证） |

## 不支持 / 未验证清单（含原因）

| 项 | 原因 |
|---|---|
| 转换 CLI 的模型转换功能 | 纯 Python（依赖 torch/transformers/sentencepiece 等），API 契约与上游一致；本移植验证聚焦 whisper 推理（预转换 model.bin），未逐一跑源模型转换（需对应源模型资产 + 转换依赖） |
| `ct2-translator` 推理 | 已构建产出；未单独跑（需翻译模型资产；等价功能经 Python API `Translator`/whisper `generate` 验证） |

## 覆盖率结论

- **CLI 安装覆盖：9/9 = 100%**（8 转换 CLI + ct2-translator 随 wheel/cmake 安装产出）。
- 转换/推理 CLI 的**功能级验证**：本移植未逐一执行（验证聚焦 whisper 推理主路径，经 Python API
  `models.Whisper.generate` 端到端验证，CPU/CUDA 一致）；CLI 为纯 Python 封装，API 契约与上游一致。
- 如需转换 CLI 功能验证：准备对应源模型（HF/fairseq 等）+ 转换依赖，逐一跑 `ct2-*-converter`（后续迭代）。