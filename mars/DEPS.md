# DEPS.md — ctranslate2-mars 依赖清单

> C++/混合项目依赖清单（精确版本单一事实源）。Python 运行依赖见各 wheel metadata；
> 构建期依赖由 `mars/scripts/build_mars.sh` 从离线 wheel 目录（`DEPS_DIR`）安装。
> 依赖模块版本保留 SDK 版本标识（mars-hpcc-github §5.2 例外③）。

## 构建期依赖（离线 wheel，DEPS_DIR）

| 依赖 | 版本 | 说明 |
|---|---|---|
| cmake | 3.31.10 | 构建系统（**必须 < 4**：cmake 4 丢弃了老子模块的 `cmake_minimum_required` 兼容） |
| ninja | 1.13 | 构建后端 |
| pybind11 | 2.13.6 | Python 绑定（`python/setup.py` 编译 `_ext`） |
| numpy | ≥1.26,<3 | 构建期 + 运行期数组交换 |
| pyyaml | ≥5.3,<7 | 运行期（模型 spec 解析） |
| pytest | — | 测试（上游 C++/Python 测试） |
| setuptools / wheel / packaging | — | wheel 打包 |

## 设备工具链（SDK 自带，非 wheel）

| 组件 | 位置 | 说明 |
|---|---|---|
| Mars HTHPCC SDK | `/opt/hpcc`（Version 3.10.2.6） | 运行时 + 库 + 头 |
| cu-bridge | `/opt/hpcc/tools/cu-bridge` | nvcc→cucc→htcc 编译链 + CUDA 兼容头/库 + CMake 模块集 |
| htcc | `/opt/hpcc/htgpu_llvm/bin` | 设备编译器（目标 htcore1000，arch 80-real） |
| 私有 toolkit root | `~/ct2-cudir` | 脚本构造：bin/nvcc+gnu、include/lib64→fa-cudir、nvvm/libdevice |

## CPU GEMM 后端

| 依赖 | 版本 | 说明 |
|---|---|---|
| OpenBLAS | 0.3.34（HASWELL） | CPU float32 GEMM；`cblas.h` + `libopenblas.so(.0)`；**捆绑入 wheel**（`$ORIGIN` rpath）。实测复用 faiss-mars 的 OpenBLAS 构建（`OPENBLAS_SRC` 可覆盖）。构建期需 C++ 兼容头处理（`stdatomic.h`/weak-omp，见 AGENTS.md §5.4） |

## 运行期 SDK 库依赖（走环境，非 wheel 捆绑）

`libctranslate2.so` 的 RUNPATH 含 `/opt/hpcc/lib{,64}` + openblas 目录 + `$ORIGIN`；以下由 Mars SDK 安装自带：

| 库 | 提供符号 | 对应 cu 概念 |
|---|---|---|
| libruntime_cu | wcuda*（cudaMalloc/cudaMemcpy/...） | CUDA 运行时 |
| libhccompiler | __hcPushCallConfiguration/__hcPopCallConfiguration | kernel launch 支撑 |
| libhpcc_mathlib_host | hc_math_func_host_*（宿主侧 min/max） | 宿主数学运行时 |
| libhcruntime | hc 运行时（libcudart.so 软链目标） | CUDA runtime |
| libhcblas | hcblas*（libcublas.so 软链目标） | cuBLAS GEMM |

## Python 运行依赖（wheel metadata）

| 依赖 | 版本 | 说明 |
|---|---|---|
| numpy | 任意兼容版 | StorageView 数组交换 |
| pyyaml | ≥5.3,<7 | 模型 spec |

## 子模块（third_party/）

| 子模块 | 用途 | 状态 |
|---|---|---|
| spdlog | 日志 | 物化（header-only） |
| cpu_features | CPU ISA 检测 | 物化 |
| cxxopts | CLI 参数 | 物化 |
| googletest | C++ 测试 | 物化（BUILD_TESTS=ON） |
| thrust（cccl） | GPU 原语 | **留空**——用 SDK `/opt/hpcc/include/thrust`（thrust::hc 后端） |
| cutlass | flash-attention | **留空**——WITH_FLASH_ATTN=OFF，不需要 |
| ruy | CPU GEMM | **留空**——WITH_RUY=OFF（用 OpenBLAS） |