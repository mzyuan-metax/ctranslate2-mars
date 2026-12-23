# ctranslate2-mars

## 1. 概述

CTranslate2 是 OpenNMT 出品的 C++/Python Transformer 高效推理库：通过权重量化、
层融合、batch 重排等优化，在 CPU 与 GPU 上加速推理并降低显存占用，支持 Whisper、
Translator、Generator、Encoder 等模型族。本仓库为 Mars HTHPCC 移植版：上游源码直移，
GPU 后端经 cu-bridge 兼容层（nvcc→cucc→htcc）编译到 Mars GPU，CPU GEMM 走 OpenBLAS，
产出捆绑自足共享库的 Python wheel。

> 上游源：[OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2)（MIT）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 4.9.4 | CUDA 后端（cu-bridge）+ CPU OpenBLAS；Whisper/Translator/Generator/Encoder |
| `4.9.4` | 4.9.4 | 与上游 tag 同名的版本分支 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**：
- GPU 后端：`WITH_CUDA=ON`，经 cu-bridge 编译链（nvcc→cucc→htcc）编译 33 个 CUDA 算子内核到 Mars GPU
- CPU 后端：OpenBLAS GEMM（float32），运行时多级 ISA 派发
- 模型与接口：`models.Whisper`（encode/generate/detect_language/align）、`Translator`、`Generator`、`Encoder`、`StorageView`
- CUDA compute type：float16 / float32 / bfloat16 / int8 / int8_float16 / int8_bfloat16 / int8_float32
- CPU compute type：float32
- Python API 全表面（见 `mars/reports/api-coverage.md`）；8 个模型转换 CLI（ct2-transformers-converter 等）
- wheel 自足：捆绑 `libctranslate2.so` + `libopenblas.so.0`（`$ORIGIN` rpath）

**不支持 / 已知限制**（逐项原因见 `mars/reports/` 与 [AGENTS.md](AGENTS.md) §7）：
- CPU int8/int16 GEMM：本移植 CPU GEMM 走 OpenBLAS，上游将 int8/int16 CPU 路径门控在 MKL/DNNL/Ruy 后端之后
- AWQ GPU 内核（gemm/gemv/dequantize）：上游为内联 PTX tensor-core 指令，`WITH_AWQ_GPU=OFF`（运行时抛出明确错误）
- FlashAttention-2：上游依赖 cutlass/cute 的 SM80 PTX 内核，`WITH_FLASH_ATTN=OFF`（回退通用注意力，结果一致）
- cuDNN conv1d：`WITH_CUDNN=OFF`（conv1d 走通用 im2col+GEMM 路径）
- 张量并行 / NCCL 多卡：`WITH_TENSOR_PARALLEL=OFF`
- Apple MPS 后端（非本平台）

## 3. 功能

CTranslate2 推理引擎：Transformer 模型的量化推理（权重 int8/int16/float16）、层融合、
batch 重排、beam search 解码、Whisper 语音转写、机器翻译与文本生成。典型场景：低延迟
高吞吐的 Transformer 推理服务。

**测试覆盖**（真机 Mars GPU 实测；清单见 `mars/reports/`）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 33/38 内核编译，whisper 主路径对拍通过 | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 6/6 检查项通过（API 表面） | [api-coverage.md](mars/reports/api-coverage.md) |
| 命令行参数 | 8/8 转换 CLI | [cli-coverage.md](mars/reports/cli-coverage.md) |

> Whisper 推理在 CPU float32、CUDA float16、CUDA float32 三路径转写文本一致（对拍通过）；
> 并经 whisperX 3.8.6 端到端验证（转写/对齐/CLI）。逐项数据见 [AGENTS.md](AGENTS.md) §6。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境编译并验证 CTranslate2，按序执行、每步报告结果、失败即止：
1. 检测运行环境：ht-smi 查 GPU 空闲；确认 /opt/hpcc SDK 与 cu-bridge 工具链在位；
2. 下载源码：git clone <本仓> 或取源码 tarball；
3. 编译：DEPS_DIR=<离线 wheel 目录> bash mars/scripts/build_mars.sh；
4. 安装：pip install --no-index --find-links <wheel 目录> dist/ctranslate2-*.whl；
5. 运行 Demo 并验证：python mars/tests/test_whisper_cuda.py（经 gpu-run.sh 排队）。
```

## 5. 编译

前置条件：Mars HTHPCC SDK（含 cu-bridge）+ Python 3.12 + 离线构建 wheel（cmake/ninja/
pybind11/numpy 等）；完整环境与包装目录见 [AGENTS.md](AGENTS.md) §4。

```bash
DEPS_DIR=~/ct2-mars-deps bash mars/scripts/build_mars.sh
# 产物：build/install/lib/libctranslate2.so + python/dist/ctranslate2-*.whl
```

## 6. 验证

```bash
# 一键全量（API 表面 + CPU/CUDA whisper；CUDA 项经 gpu-run.sh 排队）
bash mars/tests/run_all.sh

# 或单项：
python mars/tests/test_api_surface.py     # API 表面（无需 GPU）
python mars/tests/test_whisper_cpu.py     # CPU whisper 转写
~/gpu-run.sh -g 1 -t 900 python mars/tests/test_whisper_cuda.py   # CUDA float16/float32 + CPU 对拍
```

测试条件：Mars GPU（CUDA 路径）或 CPU；本地 whisper tiny.en 模型与参考音频
（`CT2_MODEL`/`CT2_AUDIO` 指定，默认 `~/ct2-mars-work/assets/`）；
逐项实测数据见 [AGENTS.md](AGENTS.md) §6，覆盖率清单见 `mars/reports/`。

## 7. 运行（Demo）

```bash
pip install --no-index --find-links <wheel 目录> dist/ctranslate2-*.whl
python - <<'PY'
import ctranslate2 as ct2, numpy as np, wave
# 加载 Whisper 模型（faster-whisper 格式目录），GPU 转写
m = ct2.models.Whisper("/path/to/tiny.en", device="cuda", compute_type="float16")
print("cuda devices:", ct2.get_cuda_device_count())
PY
```

- Demo 案例：Whisper tiny.en 语音转写（`mars/tests/test_whisper_cuda.py`，参考音频 jfk.wav）
- 模型：faster-whisper 格式目录（model.bin/config.json/tokenizer.json/vocabulary.txt）
- 转换 CLI：`ct2-transformers-converter` 等 8 个（HF/fairseq/Marian/OpenNMT 模型 → CT2 格式）

## 8. Requirements

**硬件**：Mars GPU（CUDA 路径；CPU 路径无需 GPU）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（确切构建版本见 [AGENTS.md](AGENTS.md)）；cu-bridge 工具链（SDK 自带）。

**关键依赖**（完整精确版本见 [mars/DEPS.md](mars/DEPS.md)，安装见 `mars/scripts/`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| OpenBLAS | 0.3.34 | CPU GEMM 后端（捆绑入 wheel） |
| pybind11 | 2.13.6 | Python 绑定（构建期） |
| cmake / ninja | 3.31.10 / 1.13 | 构建（cmake < 4，兼容子模块） |
| numpy | ≥1.26 | 运行期数组交换 |

依赖文件：[mars/DEPS.md](mars/DEPS.md)（C++/混合项目）。

## 9. Release 情况

- tag `v4.9.4`（与上游同名）+ GitHub Release 附预编译 wheel
  `ctranslate2-4.9.4+ctranslate24.9.4.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
- Releases 页：https://github.com/mzyuan-metax/ctranslate2-mars/releases
- 许可：MIT（上游 [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2)）

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.