# PROMPT.md — ctranslate2-mars 编译验证提示词

> 完整提示词与约束（README「提示词」节为精简版）。供 AI agent 在 Mars HTHPCC 真机环境
> 编译并验证 CTranslate2。按序执行、每步报告结果、失败即止。

## 环境检测

```bash
# GPU 空闲确认（共享机纪律：有外部负载时排队，勿抢卡）
ht-smi | tail -12
# SDK 与 cu-bridge 工具链在位
ls /opt/hpcc/Version.txt /opt/hpcc/tools/cu-bridge/bin/cucc
cat /opt/hpcc/Version.txt   # HTHPCC SDK 版本
# 构建依赖（离线 wheel 目录）
ls ~/ct2-mars-deps/   # cmake/ninja/pybind11/numpy/pyyaml/pytest/setuptools/wheel/packaging
```

## 源码获取

```bash
git clone https://github.com/mzyuan-metax/ctranslate2-mars.git
# 或取源码 tarball（Release 附件 / 离线物料）
cd ctranslate2-mars
```

## 编译

```bash
# 前置：OpenBLAS 构建目录（含 cblas.h + libopenblas.so），默认复用 faiss-mars 的
#       ~/faiss-mars-build/openblas/src；可用 OPENBLAS_SRC 覆盖
# 前置：fa-cudir（CUDA 兼容头/库源），默认 ~/fa-cudir；脚本据此构造私有 toolkit root ~/ct2-cudir
DEPS_DIR=~/ct2-mars-deps bash mars/scripts/build_mars.sh
# 产物：
#   ~/ct2-build/install/lib/libctranslate2.so
#   python/dist/ctranslate2-4.9.4+ctranslate24.9.4.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
```

构建要点（详见 AGENTS.md §4/§5）：
- cu-bridge 编译链（nvcc→cucc→htcc），目标 `htcore1000`（`CT2_CUDA_ARCHITECTURES=80-real`）
- `WITH_CUDA=ON WITH_CUDNN=OFF WITH_FLASH_ATTN=OFF WITH_TENSOR_PARALLEL=OFF WITH_AWQ_GPU=OFF`
- CPU GEMM 走 OpenBLAS（`WITH_MKL=OFF WITH_OPENBLAS=ON`）
- cmake 必须 < 4（pin 3.31.10）；`-Xcompiler=-fPIC`（PIC 墙）
- 长构建 nohup detach + 轮询（htcc 内核编译重，`-j 8` 为共享机上限）

## 安装

```bash
python3.12 -m venv ~/venv-ct2
~/venv-ct2/bin/pip install --no-index --find-links ~/ct2-mars-deps numpy pyyaml
~/venv-ct2/bin/pip install --no-index --find-links ~/ct2-mars-work/ctranslate2-mars/python/dist \
    ctranslate2-4.9.4+ctranslate24.9.4.hpcc3.10.2.6-py3-none-any.whl  # 或对应 cp312 wheel
~/venv-ct2/bin/python -c "import ctranslate2; print(ctranslate2.__version__, ctranslate2.get_cuda_device_count())"
```

## 运行 Demo 并验证

```bash
cd ctranslate2-mars
export LD_LIBRARY_PATH=/opt/hpcc/lib64:/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:$LD_LIBRARY_PATH

# 1. API 表面（无需 GPU）
~/venv-ct2/bin/python mars/tests/test_api_surface.py

# 2. CPU whisper 转写
~/venv-ct2/bin/python mars/tests/test_whisper_cpu.py

# 3. CUDA whisper（float16/float32 + CPU 对拍）——经 GPU 队列
~/gpu-run.sh -g 1 -t 900 ~/venv-ct2/bin/python mars/tests/test_whisper_cuda.py

# 测后清场确认
ht-smi | tail -6   # 应 no process found
```

验证判据（详见 AGENTS.md §6）：
- test_api_surface：6/6 PASS
- test_whisper_cpu：转写含 JFK 关键词（fellow/country），PASS
- test_whisper_cuda：CUDA float16/float32 转写文本与 CPU float32 一致，PASS
- `get_cuda_device_count()` ≥ 1；CUDA compute types 含 float16/float32

## 约束

- 共享 GPU 机：测试前 `ht-smi` 确认空闲，经 `gpu-run.sh` 排队，测后确认无遗留进程（禁 `pkill -f`）。
- 编译限核：`taskset -c 0-7 nice -n 10`（build_mars.sh 已封装）。
- 离线环境：pip 一律 `--no-index --find-links`，禁触网索引。
- 模型资产：whisper tiny.en（faster-whisper 格式目录）+ 参考音频，置于 `--model-dir/--audio` 指定路径。