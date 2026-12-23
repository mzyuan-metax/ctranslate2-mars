# AGENTS.md — ctranslate2-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：CTranslate2（OpenNMT 的 C++/Python Transformer 高效推理库，上游
  [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2)），内部版本线 **v4.9.4**
  （与上游 tag 同名；CMake `project(ctranslate2)` + `python/ctranslate2/version.py`）。
- **Mars 版本**：`ctranslate24.9.4-hpcc3.10.2.6`（wheel 本地版本段经 PEP 440 规范化为
  `+ctranslate24.9.4.hpcc3.10.2.6`，以 pip install 实测为准）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 `htcore1000`（编译目标 `CMAKE_CUDA_ARCHITECTURES=80-real`，
  cu-bridge 映射到 htcore1000；设备报告 major=8 minor=0）。
- **迁移概要**：上游 CUDA/C++ 源码直移 + cu-bridge 编译链适配（nvcc→cucc→htcc），非符号重写。
  CUDA 运行时/cuBLAS/cuRAND 经 cu-bridge 兼容头映射到 hc 栈（cudaMalloc→wcudaMalloc、
  cublas→hcblas、curand→hcrand）；thrust/cub 用 SDK 移植头（`/opt/hpcc/include`）；
  CPU GEMM 走 OpenBLAS。少量源码适配详见 §5（均为编译墙/前端合规处置，不改算法语义）。
- **产物**：Python wheel `ctranslate2-4.9.4+ctranslate24.9.4.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （10,579,069 B，sha256 `61e4fc63f42880bdb5aa89e510094b580986b80cd850373072e40e2c7cef4778`）；
  核心库 `libctranslate2.so.4.9.4`（15MB）+ CLI `ct2-translator` + C++ 测试 `ctranslate2_test`。
  wheel 捆绑 `libctranslate2.so.4`（SONAME 名，匹配 `_ext.so` 的 DT_NEEDED、可从 `$ORIGIN` 解析）
  + `libopenblas.so.0`；SDK 库依赖走环境。
- **分支**：`main`（基线）+ `4.9.4`（版本分支）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **本包案例**：cu-bridge 纯 CUDA/C++ 工程 CMake 构建（与 cv-cuda-mars 同路线）——方法论见
  `mars-hpcc-offline-build` 技能 §7.2 与 `cv-cuda-mars` 仓 AGENTS.md（私有 toolkit root、
  SDK cu-bridge CMake 模块集、htcc 严格前端处置）。
- **转换 CLI**：`mars-hpcc-convert` 技能——本包未用（上游源码直移，非命名迁移路线）。

## 3. 目录结构

- `src/` — C++ 主机侧 + `src/cuda/`（CUDA 运行时/分配器/thrust 原语）+ `src/ops/`（算子，
  `*_gpu.cu` 为设备内核）+ `src/cpu/`（CPU 后端 + OpenBLAS GEMM）
- `include/ctranslate2/` — 公共 C++ 头
- `python/` — pybind11 绑定（`cpp/`）+ Python 包（`ctranslate2/`，含 `converters/` 8 个转换 CLI）
- `cli/` — `ct2-translator` 命令行
- `tests/` — 上游 C++ 测试（gtest）
- `third_party/` — spdlog/cpu_features/cxxopts/googletest（子模块）；thrust/cutlass/ruy 留空
  （thrust/cub 用 SDK 头，cutlass 仅 flash-attention 用已关，ruy 未启用）
- `mars/` — 移植新增：`scripts/build_mars.sh`（构建编排）、`tests/`（API/whisper 验证）、
  `reports/`（覆盖率清单）、`PROMPT.md`、`DEPS.md`、`README.orig.md`（上游 README 备份）

## 4. 构建指南

### 4.1 前置（SDK / 工具链）

- Mars HTHPCC SDK（`/opt/hpcc`，含 cu-bridge `/opt/hpcc/tools/cu-bridge`）
- gcc ≥ 9.4（实测 11.4）、cmake 3.31.10（**必须 < 4**，见 §5.1）、ninja、Python 3.12
- 离线构建 wheel：cmake/ninja/pybind11/numpy/pyyaml/pytest/setuptools/wheel/packaging
- OpenBLAS 源码/构建目录（含 `cblas.h` + `libopenblas.so(.0)`；实测复用 faiss-mars 的
  OpenBLAS 0.3.34 HASWELL 构建）

### 4.2 环境变量（build_mars.sh 已封装）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_PATH=$HOME/ct2-cudir          # 私有 toolkit root（见 4.3）
export CT2_CUDA_ARCHITECTURES=80-real     # 钉单架构（SDK 模块会注入多架构默认值）
export PATH=$HOME/venv-ct2/bin:$CUDA_PATH/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
```

### 4.3 私有 toolkit root（ct2-cudir）

CMake 的 CUDA 语言检测要求 `<toolkit_root>/nvvm/libdevice` 存在；构造私有 root（不污染共享 fa-cudir）：

```bash
mkdir -p ~/ct2-cudir/bin ~/ct2-cudir/nvvm/libdevice
cp ~/fa-cudir/bin/nvcc ~/fa-cudir/bin/gnu ~/ct2-cudir/bin/
ln -sfn ~/fa-cudir/include ~/ct2-cudir/include
ln -sfn ~/fa-cudir/lib64  ~/ct2-cudir/lib64
```

### 4.4 构建步骤

```bash
DEPS_DIR=~/ct2-mars-deps bash mars/scripts/build_mars.sh
```

脚本编排：venv 离线装构建依赖 → 私有 toolkit root → OpenBLAS C++ 兼容头（§5.4）→
cmake configure（`WITH_CUDA=ON WITH_CUDNN=ON WITH_FLASH_ATTN=OFF WITH_TENSOR_PARALLEL=OFF
WITH_AWQ_GPU=OFF WITH_MKL=OFF WITH_OPENBLAS=ON`，cuDNN 经 bridge hcDNN 须显式
`-DCUDNN_LIBRARIES=$SDK/lib/libhcdnn.so -DCUDNN_INCLUDE_DIR=$SDK/tools/cu-bridge/include`（§5.12），
`CMAKE_MODULE_PATH=SDK cu-bridge 模块集`，
`-DCMAKE_CUDA_FLAGS=-std=c++17 -Xcompiler=-fPIC`，链接 `-lruntime_cu -lhccompiler -lhpcc_mathlib_host`）
→ `cmake --build -j 8` → install → wheel（捆绑 so + `$ORIGIN` rpath）。

资源提示：htcc 内核编译重负载，`-j 8` 为共享机安全上限；长构建 nohup detach + 轮询。

## 5. 已知问题与规避（实机编译总结）

1. **cmake 4.x 不兼容老子模块**（cpu_features 等 `cmake_minimum_required` 旧声明）→ venv pin `cmake==3.31.10`。
2. **`find_package(CUDAToolkit 11.0)` 失败**（nvcc 报 "htcc version 1.0.0" 非 CUDA x.y.z，版本解析失败）
   → 改 QUIET 探测 + 失败时手工声明 CUDA 11 兼容面：`CUDA::cudart`→fa-cudir `libcudart.so`（→libhcruntime.so）、
   `CUDA::cublas`→`/opt/hpcc/lib/libhcblas.so`。
3. **SDK CMake 模块强制注入多架构 70;75;80** → `CT2_CUDA_ARCHITECTURES=80-real`（enable_language 后生效）钉单架构。
4. **OpenBLAS `common.h` 的 `stdatomic.h` 在 gcc-11 C++ TU 解析失败**（`_Atomic` 是 C-only）+ weak OpenMP 声明
   与 `<omp.h>` 的 noexcept 冲突 → 构建时生成私有 OpenBLAS C++ 兼容头目录（拷贝头 + C++ TU 下 `#undef HAVE_C11`
   回退 `__sync` 锁路径 + 移除 weak omp 声明，`<omp.h>` 提供真声明）。
5. **SDK thrust 是厂商改造版——无 `thrust::cuda`，后端改名 `thrust::hc`** → `THRUST_CALL` 宏加
   `CT2_THRUST_HC_BACKEND` 分支（`thrust::hc::par_nosync`）；CUB 仍是标准 `namespace cub` 无碍。
6. **thrust 迭代器拒绝 `__device__`-only functor**：`transform_iterator`/`permutation_iterator` 对自定义 functor
   报 "super_t is not a direct or virtual base" / "no type named 'iterator_system'"——根因是 `std::invoke_result`
   要求 host 可调用，`__device__`-only functor 在 host 上下文不可调用引发级联失败（探针 p2a-e 实证：加 `__host__` 即 PASS）
   → 给所有流入 thrust 的自定义 functor `operator()` 加 `__host__`（保留 `__device__`）：helpers.h 37 处 +
   8 个 half/bf16 math 特化（sin/cos/exp/log）加 `#ifdef __CUDA_ARCH__` 守卫（设备走 hsin/hcos/hexp/hlog，
   host 回退 `__half(sinf(float(x)))` 形式，host 副本仅参与类型萃取不执行）；primitives.cu 5 处
   （convert_via_float/perm_indices_2d/3d/4d/exp_minus_max_func）；gather/tile/concat/bias_add 各 1-2 处。
   依据：bridge `__half` 有宿主侧 `operator+/-/*`/比较 + HOSTDEVICE `operator float()`/`__half2float`/`__float2half`。
7. **`__dp4a` 未声明**（grouped_moe_gpu.cu，htcc 无 `__dp4a`，但 `-D__CUDA_ARCH__=800`≥610 触发该分支）
   → `__HPCCCC__` 分支改用 SDK hckl 原生 `__hckl_sdot4(char4, char4, int, false)`（探针实证设备期可用、免 include；
   s=false 即 `__dp4a` 有符号语义）；NVIDIA 路径保留 `__dp4a`，更老 CUDA 走字节循环回退。
8. **PIC 墙**：SDK `CMakeCUDAInformation` 不传播 `POSITION_INDEPENDENT_CODE`（htcc 编译的 `.cu.o` 默认非 PIC，
   链入共享库报 R_X86_64_32S 重定位）→ `CMAKE_CUDA_FLAGS` 加 `-Xcompiler=-fPIC`（探针实证 cu-bridge 接受）。
9. **`StorageView.from_array` 要求 C-contiguous 内存**：mel filterbank 投影可能留下非连续视图（transpose/slice）
   → 调用侧 `np.ascontiguousarray(...)`（测试脚本已修）。
10. **`WhisperGenerationResult` 无 `.text` 属性**（属性为 logits/no_speech_prob/scores/sequences/sequences_ids）
    → 解码 `sequences`（BPE：`Ġ`=空格前缀、`<|...|>`=特殊符丢弃；faster-whisper 在消费侧做同样解码）。
11. **wheel 捆绑库名必须用 SONAME**：`_ext.so` 的 DT_NEEDED 是 `libctranslate2.so.4`（构建产物 SONAME），
    若 wheel 以 `libctranslate2.so`（无版本名）捆绑，干净机器上 `$ORIGIN` 无法解析（ImportError）——
    仅当构建机 RPATH 恰含 install/lib 时才碰巧可用（掩盖问题）。→ build_mars.sh 以 `libctranslate2.so.4`
    捆绑（setup.py package_data glob `*.so.*` 收录）；`libopenblas.so.0` 名已匹配其 SONAME 无需改。
    另：CPU int8 weight-only 回退（§7）——`try_weight_only_int8<Device::CPU>` dequant→sgemm + `mayiuse_int8(CPU)`
    开放 + `model.cc` conv 权重 CPU 转 float_dtype（OpenBLAS 无 int8 conv GEMM）。
12. **cuDNN conv1d 经 bridge hcDNN**（`WITH_CUDNN=ON`）：平台无 `libcudnn.so`（真库 `libhcdnn.so`），
    CT2 `find_library(CUDNN_LIBRARIES NAMES cudnn)` 探不到 → 须显式 `-DCUDNN_LIBRARIES=$SDK/lib/libhcdnn.so`
    + `-DCUDNN_INCLUDE_DIR=$SDK/tools/cu-bridge/include`（bridge `cudnn.h`→`bridge/dnn/cudnn_wrapper.h` 映射
    cudnn*→hcdnn*，CT2 conv1d 所用 17 API + 9 类型全覆盖，libhcdnn.so 导出 290 hcdnn* 符号）。
    conv1d_cudnn_gpu.cu 经 cu-bridge 编译通过；CMake 在 WITH_CUDNN=ON 时以它替换 conv1d_gpu.cu（互斥），
    CUDA conv1d 全走 cuDNN。真卡对拍：whisper CUDA float16/float32 == CPU float32（§6/§7）。

## 6. 验证状态（真卡）

环境：Mars GPU（htcore1000）、HPCC SDK 3.10.2.6、Python 3.12 隔离 venv（venv-ct2）。
wheel sha256 `61e4fc63...4778`（10,579,069 B；含 A4 CPU int8 + A1 cuDNN conv1d）。

- ✅ 全量构建通过（cu-bridge 链，htcore1000；`-Xcompiler=-fPIC` + LTO 关 + 全局 PIC；libctranslate2.so.4.9.4 15MB）
- ✅ pip install 实测通过；`import ctranslate2` ✓ version 4.9.4；`get_cuda_device_count()=2`
- ✅ **API 表面**（test_api_surface）6/6 PASS：imports / DataType·Device enums / device queries /
  StorageView（from_array·shape·dtype·device·to_device 往返）/ Whisper 接口 / Translator·Generator 类型
- ✅ **CPU whisper**（test_whisper_cpu，float32）：转写含 JFK 关键词（fellow/country），PASS
- ✅ **CUDA whisper**（test_whisper_cuda，经 gpu-run 排队）：float16 与 float32 转写文本与 CPU float32 **完全一致**，PASS
- ✅ CUDA compute types：`{float16, float32, bfloat16, int8, int8_bfloat16, int8_float16, int8_float32}`；CPU：`{float32, int8, int8_float32}`（int8 为 weight-only 回退）
- ✅ **CPU int8 weight-only**（test_whisper_cpu `--compute-type int8` / `int8_float32`）：tiny.en 转写与
  float32 关键词一致（fellow/country），PASS；权重 int8 内存、激活 float32、conv 走 float32
- ✅ **cuDNN conv1d**（WITH_CUDNN=ON，经 bridge hcDNN）：whisper CUDA float16/float32 转写与 CPU float32
  **完全一致**（conv1d 经 hcdnn），test_whisper_cuda PASS——hcdnn conv 对 conv1d-as-2d（kernel=3）运行时正确
- ✅ CUDA 分配器：`cuda_malloc_async`（运行时日志确认）
- ✅ **whisperX 3.8.6 端到端**（消费侧验证）：transcribe（cuda，load 9.5s + 转写 0.98s，文本精确）/
  alignment（wav2vec2 词级时间戳）/ CLI e2e（五格式输出）全 PASS
- ✅ **Qwen3-0.6B 真实 LLM 端到端**（`/mnt/data1/models/Qwen3-0.6B`，2026-12-24）：`TransformersConverter`
  转换（`Qwen3Loader`，fp16 `model.bin` 1.19GB + `vocabulary.json`）+ 单卡 CUDA 生成（`Generator(device="cuda",
  compute_type="float16")`，greedy `sampling_temperature=0`）——输入 `"The capital of France is"` → 连贯输出
  `"…Paris. The capital of Italy is Rome. The capital of Spain"`，**QWEN3_CUDA_INFER_PASS**。验证 CT2-mars
  超越 whisper、能跑真实 decoder-only LLM（转换→加载→CUDA 生成→分词解码全链路）。转换环境：venv-whisperx
  的 transformers 4.57.6 + venv-ct2 的 ctranslate2 4.9.4（PYTHONPATH 组合，py3.12）。
  **qwen3_moe 不可转换**（实测）：`ValueError: No conversion is registered for the model configuration
  Qwen3MoeConfig`（支持列表含 Qwen2Config/Qwen3Config dense，无 MoE）→ `/mnt/data1` 的 Qwen3-235B-A22B-AWQ /
  Qwen3-30B-A3B-AWQ（均 `Qwen3MoeForCausalLM`）**无法转换**；AWQ 端到端需 dense AWQ 模型（Qwen2/Qwen3Config）。
- ✅ GPU 闭环：测试经 gpu-run.sh 排队，测后 ht-smi `no process found`、无遗留进程

### 测试覆盖明细

- 算子：`mars/reports/ops-coverage.md`（38 CUDA_SOURCES，33 编译；whisper 主路径对拍）
- 函数 API：`mars/reports/api-coverage.md`（API 表面 + compute types + StorageView/Whisper 接口）
- 命令行：`mars/reports/cli-coverage.md`（8 转换 CLI）
- 复现入口：`mars/tests/`（test_api_surface / test_whisper_cpu / test_whisper_cuda / mel_features）

## 7. 已知限制/边界

- **CPU int8 为 weight-only 回退**：本移植 CPU GEMM 走 OpenBLAS；上游将精确 int8 GEMM（s8s8s32）门控在
  MKL/DNNL/Ruy 后端之后（本平台无这些后端）。本移植实现 weight-only int8 回退：
  `Gemm::try_weight_only_int8<Device::CPU>` 将 int8 权重按 per-row scale dequant 到 float32 + OpenBLAS sgemm
  （权重内存保持 int8、激活 float32，即 int8_float32 语义），`mayiuse_int8(CPU)` 开放，
  CPU compute types = `{float32, int8, int8_float32}`。conv 权重在 CPU 上以 float32 运行
  （OpenBLAS 无 int8 conv GEMM，与 CUDA/DNNL 同处置——`model.cc` 加载期 conv 权重转 float_dtype）。
  int8_float16/int8_bfloat16（CPU）未开放（需 fp16/bf16 激活支持，OpenBLAS 仅 float32）。
- **AWQ GPU 内核可移植路由已实施 + 构建级验证**（`WITH_AWQ_GPU=OFF` → dequant + hcblas Gemm 路由；**转支持进行中，待 AWQ 模型端到端**）：上游
  awq/{gemm,gemv,dequantize}_gpu.cu 为内联 PTX tensor-core 指令（mma.sync/f16x2 sub·fma/lop3.b32/ldmatrix），
  cu-bridge 无 PTX 指令级翻译；运行时 AWQ GPU 路径抛明确错误。**dequantize_s4_to_fp16x2 可移植重写已真卡验证**：
  `lop3.b32`（immLut=0xea，即 `(a&b)|c`）→ 纯 C 位运算 `(x & mask) | magic`；`sub.f16x2`/`fma.rn.f16x2` →
  `__hsub2`/`__hfma2`（标准 fp16x2 intrinsic，htcore1000 可编译）；magic number（`0x64006400`=fp16{1024,1024}、
  `0x2c002c00`={1/16}、`0xd400d400`={-64}）为 fp16 位模式常量原样保留。spike（`~/awq-spike/deq.cu`）经 cu-bridge
  nvcc 编译 + 真卡运行：20000 随机 int4 打包 uint32 → portable dequant 输出与 host 位模拟参考 **mismatches=0 / maxerr=0**
  （DEQ_PASS）——AWQ s4→fp16 dequant 在 Mars 精确可移植。**可移植路由已实施 + 构建级验证（真机）**：① dequantize.cuh /
  dequantize_gpu.cu 改 portable（同上；scale·(w−zero) 经 `awq_scale_zero`=`__hsub2`+`__hfma2`）；② gemm.cc/gemv.cc 的
  `CT2_WITHOUT_AWQ_GPU` 分支由 throw 改为 **DequantizeAwq(b,scale,zero→fp16) + 基类 Gemm（hcblas）**（与 layers/common.cc:422
  大批量路径同构；GemmAwq/GemvAwq 均继承 Gemm）；③ dequantize.cc 移除 throw 恒 dispatch；④ CMakeLists `NOT WITH_AWQ_GPU`
  现仅排除 PTX gemm_gpu/gemv_gpu.cu、**保留 portable dequantize_gpu.cu**。真机构建 `libctranslate2.so.4.9.4`（15,264,056 B）
  编译+链接成功、`Gemm`/`GemmAwq`/`GemvAwq`/`DequantizeAwq` operator() 符号全导出（T）、`ninja: no work to do`。
  **剩余**：端到端验证需 **dense** AWQ 模型——`/mnt/data1/models` 的 AWQ 模型（Qwen3-235B-A22B-AWQ /
  Qwen3-30B-A3B-AWQ）均 `Qwen3MoeForCausalLM`（qwen3_moe），CT2 无 MoE 转换器（实测 ValueError）不可转换；
  需改用 dense AWQ 模型（如 Qwen2.5-7B-Instruct-AWQ → `Qwen2Config` ✓）。模型到位后跑 AWQ 推理对拍即完成端到端。
  （AWQ 上游本就 GPU-only；whisper 主路径不涉及。）
- **FlashAttention-2 禁用**（`WITH_FLASH_ATTN=OFF`；四后端评估后对 CT2 无现成可行路线）：上游
  flash_attention_gpu.cu 的 vendored FA2（32 个 `flash_fwd_*.cu`）依赖 cutlass/cute 的 SM80 PTX 内核，cu-bridge 无
  PTX 指令级翻译、且 CT2 cutlass 子模块为空 → 现状回退通用注意力（MultiHeadAttention），whisperX 端到端结果一致。
  CT2 调用链已定界：`FlashAttention::compute` → 建 `Flash_fwd_params` → `run_mha_fwd(params, stream, force_split)`
  （唯一 chokepoint，flash_attention_gpu.cu:354 单点调用）→ FA2 模板 `run_mha_fwd_<T,Headdim>`（flash_fwd_*.cu 编译）。
  **四后端评估（全部阻塞或中重量）**：
  ① SDK `libhcFlashAttn.so`（hcFlashAttn 2.0.0，FA2 移植，公开 C API `mha_fwd`/`mha_fwd_kvcache`/`mha_varlen_fwd`，
  与 CT2 调用同形）——cu-bridge 编译 + 链接通过，但真卡 spike 实证**不可靠**：encoder（SQ=SK=64,fp16）在某一 spike
  配置下输出全有限（复现 3 次），近乎相同的变体（仅 tensor 声明风格 / int-vs-size_t / 填充尺度微异、个别伴 HTKW 队列
  创建超时+重试）**一致全 NaN**；kvcache/decode（seqlen_q=1）与 concat 替代方案亦全 NaN（小输入本不应溢出）；SDK 无
  示例/文档 → 提示内核内部脆弱（疑似越界读/对齐或竞争敏感），**不宜作生产推理后端**。
  ② `hcflashinfer`（`/opt/hpcc/include/hcflashinfer`，完整 FlashInfer 移植、header-only 模板：attention/decode/prefill/gemm/
  fused_moe/mla + `*_htcore1000/1500.cuh` 原生内核）——**已 spike（真机）**：`attention/prefill.cuh` 头经 cu-bridge 编译通过
  （NVCC_RC=0；cute/hctlass 在 `/opt/hpcc/include/{cute,hctlass}`）→ 内核技术上可在 Mars 构建；但直接实例化
  `SinglePrefillWithKVCacheDispatched<128,128,kNone,…,DefaultAttention<false×4>,Params>` 撞 FlashInfer 内部模板深坑——
  `KernelTraits<MaskMode::kNone,128,…>` 缺 `KV_THR_LAYOUT_ROW/COL` 成员、`produce_kv`/`get_permuted_offset`/`logits_transform`
  调用签名不匹配（NVCC_RC=1/74）；SDK 无高层 wrapper（仅底层 `…Dispatched` 模板）、无示例，`AttentionVariant` 需
  `DefaultAttention<use_custom_mask,use_sliding_window,use_logits_soft_cap,use_alibi>` 模板参；flashinfer-mars（本工作区移植）
  是 Python/AOT fatbin + torch 面向，CT2（独立 C++）无法复用。**结论：hcflashinfer 内核可编译，但要跑通需逆向 FlashInfer
  内部模板机器（KernelTraits/合法配置）+ CT2 FA2→FlashInfer 底层的适配，工作量与 whisper 收益（注意力非 tiny 瓶颈）不成比例 → ② 亦不成立。**
  ③ `flash-attention-mars`（FA2 源码为 Mars 构建、本工作区已真卡验证）——其产物 `flash_attn_2_cuda.cpython-312-*.so`
  是 **PyTorch C 扩展**（ldd 实测需 libtorch/libc10/libtorch_cpu），而 CT2 是独立 C++ 引擎（venv-ct2 无 torch、
  setup.py 无 torch 依赖）→ **无法加载其 .so**（虽导出 6 个 mha_fwd 符号但包裹于 torch 扩展）。
  ④ 修复 CT2 vendored FA2——**物料经核实离线齐备**：cutlass 源码真机多处可得（`fa3-src/flash-attention/csrc/cutlass`、
  xformers/tvm/tilelang 的 `3rdparty/cutlass`），SDK 自带 hctlass+cute（`/opt/hpcc/include/{hctlass,cute}`，flash-attn-4-mars
  即用此）；但 CT2 cutlass 子模块为空、vendored flash_fwd_*.cu 写的是 NVIDIA cutlass/cute SM80 API → 可行性 hinge 在
  "把 CT2 FA2 内核对齐到 Mars cutlass/cute"。可行性有实机先例：flash-attn-mars 的 `csrc/{flash_attn,hctlass}` 即 FA2+hctlass 在 Mars 构建成功；但 CT2 与 flash-attn-mars 的 FA2 代码库结构不同（CT2 `flash_fwd_*.cu` 为 408B thin 实例化、内核逻辑在其 include 的 cutlass/cute headers），且 **hctlass 用 `namespace hctlass`（非 `cutlass::`）**、CT2 FA2 用 `cutlass::half_t` 等 → 非 include 映射可解，需 CT2 FA2 headers （kernel_traits.h/flash_fwd_kernel.h 等）**源码级 cutlass::→hctlass:: 命名空间+API 适配**，hctlass 对 CT2 所用 cutlass/cute 特性（layout/gemm/cute algorithm）的 API 覆盖度未证实；flash-attn-mars 的 FA2 结构（csrc/flash_attn/{flash_api,flash_kernel,…}）与 CT2 不同源、非直接模板；且 **hctlass 纯 `namespace hctlass`（473 头、0 个 cutlass:: 兼容层）→ 无 shim 捷径**，CT2 FA2 的 cutlass::half_t/layout/gemm/cute 用法须逐一源码适配到 hctlass::（先例：flashinfer-mars 技能明载 CUTLASS→hcTlass 替换，属完整项目级工作）→ 路线④定为**重量级、高不确定性研究移植**（非增量工作）。
  **集成机制（若启动 ①/④，已探明）**：唯一 chokepoint = `run_mha_fwd`（:354），改其体映射 params→后端（q/k/v/out 经
  `make_tensor4d(ptr,dtype,B,seqlen,heads,d,batch/row/head strides,1)`、lse 经 `make_tensor3d`，CT2 StorageView strides
  直接对应；offset==0→`mha_fwd`、offset>0→`mha_fwd_kvcache`）；CMakeLists `WITH_FLASH_ATTN=ON` 块（add_definitions
  + 32 vendored 源 + set_source_files_properties）→ 保留 add_definitions、移除 vendored 源、改链接目标库。vendored
  `flash.h`（178 行，仅依赖 vector/cstdint/cuda_runtime、无 cutlass）可留作 `Flash_fwd_params` 定义。
  **结论**：FA 对 CT2 无现成可行路线，属独立中重量后续项；对 whisper（30s 窗 ~1500 token、tiny 模型注意力非瓶颈）
  收益中等。替代生态：flash-attention-mars / flash-attn-3-mars / flash-attn-4-mars（FA4 原生，21 TFLOPS）——但均为
  PyTorch 面向，CT2（C++）复用需各自适配。
- **cuDNN conv1d 已启用**（`WITH_CUDNN=ON`，经 bridge hcDNN）：conv1d_cudnn_gpu.cu 经 cu-bridge 对
  bridge `cudnn.h`（`$SDK/tools/cu-bridge/include`，映射 cudnn*→hcdnn*）编译、链接 `libhcdnn.so`。
  平台无 `libcudnn.so`，须显式 `-DCUDNN_LIBRARIES=$SDK/lib/libhcdnn.so` + `-DCUDNN_INCLUDE_DIR`（见 §5.12）。
  CMake 在 WITH_CUDNN=ON 时以 conv1d_cudnn_gpu.cu 替换 conv1d_gpu.cu（互斥），故 CUDA conv1d 全走 cuDNN。
  whisper conv1d（conv1d-as-2d，kernel=3）真卡对拍：CUDA float16/float32 与 CPU float32 一致（§6）。
- **张量并行/NCCL 多卡**（发布配置 `WITH_TENSOR_PARALLEL=OFF`；**A2 构建级已验证**）：nccl.h 是类型 shim + 35 静态
  wrapper 直转 hccl*（libhccl.so 65 个 hccl* 符号、MPI /opt/hpcc/ompi）。**构建级验证（真机）**：`WITH_TENSOR_PARALLEL=ON` +
  `-DNCCL_INCLUDE_DIR=$SDK/tools/cu-bridge/include -DNCCL_LIBRARY=$SDK/lib/libhccl.so -DCMAKE_PREFIX_PATH=/opt/hpcc/ompi`
  → configure 通过（`find_package(MPI REQUIRED)`+`find_package(NCCL REQUIRED)` 均命中：MPI_C/CXX=libmpi.so v3.1、NCCL include=shim）、
  `nccl_ops.cc`/`nccl_ops_cpu.cc`/`nccl_ops_gpu.cu` 经 cu-bridge 编译、`libctranslate2.so.4.9.4`（15222312 B，+35KB TP 代码）
  链接 `libhccl.so`+`libmpi.so.40`（+ MPI 依赖 libopen-pal/libpmix/libhwloc）、build exit 0——**nccl→hccl 张量并行在
  全构建+链接层面可行**（CMakeLists 626-639：TP=ON 时 find MPI/NCCL + 链接 + `-DCT2_WITH_TENSOR_PARALLEL`）。
  但 **Whisper 模型不 TP-aware**——whisper.cc 不用 ScopedMPISetter/affected_by_tp（TP 机制仅 transformer.cc/
  attention.cc/attention_layer.cc 等 Transformer 路径使用）→ TP 对 whisper 无收益，发布保持 OFF（单卡推理；
  TP=ON wheel 对 whisper 无收益且增 hccl/mpi 依赖）。**修正（实证）**：Python API **确实暴露** `tensor_parallel`——
  pybind `Translator`/`Whisper`/`Generator` 的 `__init__` 均接受 `tensor_parallel=True`（translator.cc:296 /
  whisper.cc:187 / generator.cc:147，已装 CT2 docstring 实证；此前"未暴露"判断有误）。**A2 运行时双卡验证按用户
  决定暂缓（目前不进行双卡）**：单卡路径已用 Qwen3-0.6B（`Qwen3ForCausalLM`，TP-aware，§6 QWEN3_CUDA_INFER_PASS）
  验证；双卡对拍 `tensor_parallel=True, device_index=[0,1]`（对拍 harness `mars/tests/test_tp_dual_gpu.py` 已预置）
  待将来开放双卡时执行。TP 能力面向 TP-aware Transformer/翻译模型（**构建路径已验证**）。
- **SDK 库依赖走环境**：libctranslate2.so 的 RUNPATH 含 `/opt/hpcc/lib{,64}` + openblas 目录 + `$ORIGIN`；
  libruntime_cu/libhccompiler/libhpcc_mathlib_host/libhcruntime/libhcblas 由 Mars SDK 安装自带（非 wheel 捆绑）。
- **Drama3/fish_dac（TTS 模型，实验性）**：内核已编译（grouped_moe 用 __hckl_sdot4），但未做模型级验证
  （非 whisper 主路径）；如实记录为未验证面。

## 8. 相关技能

- `mars-hpcc-offline-build`：离线真卡机 venv 编译运行方法论（cu-bridge 编译链）
- `cv-cuda-mars` 仓 AGENTS.md：cu-bridge 纯 CUDA 工程 CMake 构建首个案例（私有 toolkit root、htcc 前端处置）
- `mars-hpcc-github`：仓库命名/描述/commit/README/AGENTS/Release/mars 版本命名 + 发布 SOP + 禁串审计
- `mars-hpcc-dev-libraries` / `mars-hpcc-dev-runtime`：hcBLAS/hcDNN/hcrand/hc_runtime API 参考