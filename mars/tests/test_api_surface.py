#!/usr/bin/env python3
"""API surface verification for the Mars CTranslate2 build.

Checks the public Python API surface used by downstream consumers
(e.g. whisperX): module imports, enums, device queries, StorageView
operations, and the Whisper model interface (encode / generate /
detect_language / align presence).

Exit code 0 = pass.
"""

import sys

FAILURES = []


def check(name, fn):
    try:
        fn()
        print(f"  ok   {name}")
    except Exception as e:  # noqa: BLE001
        FAILURES.append(f"{name}: {e}")
        print(f"  FAIL {name}: {e}")


def main():
    import ctranslate2 as ct2

    print(f"ctranslate2 {ct2.__version__}")

    def _imports():
        from ctranslate2 import (DataType, Device, Generator, StorageView,
                                 Translator, get_cuda_device_count,
                                 get_supported_compute_types, set_random_seed)
        from ctranslate2.models import Whisper
        from ctranslate2.logging import set_log_level
    check("imports (core + models.Whisper + logging)", _imports)

    def _enums():
        # CT2 4.x exposes lowercase enum members.
        for m in ("float16", "float32", "int8", "bfloat16"):
            assert hasattr(ct2.DataType, m), f"DataType.{m} missing"
        for m in ("cpu", "cuda"):
            assert hasattr(ct2.Device, m), f"Device.{m} missing"
    check("DataType/Device enums", _enums)

    def _device_queries():
        n = ct2.get_cuda_device_count()
        assert isinstance(n, int) and n >= 0
        cpu_types = ct2.get_supported_compute_types("cpu")
        # This port builds the CPU GEMM backend on OpenBLAS: float32 only.
        # (int8/int16 CPU paths are gated upstream behind MKL/DNNL/Ruy.)
        assert "float32" in cpu_types, f"cpu compute types: {cpu_types}"
        if n > 0:
            cuda_types = ct2.get_supported_compute_types("cuda")
            assert "float16" in cuda_types and "float32" in cuda_types, \
                f"cuda compute types: {cuda_types}"
    check("device queries (get_cuda_device_count / compute types)", _device_queries)

    def _storage_view():
        import numpy as np
        # StorageView is constructed via from_array (no public ndarray constructor);
        # public surface is shape/dtype/device/device_index/to/to_device.
        arr = np.ascontiguousarray(np.arange(12, dtype=np.float32).reshape(3, 4))
        a = ct2.StorageView.from_array(arr)
        assert list(a.shape) == [3, 4], f"shape={a.shape}"
        assert a.dtype == ct2.DataType.float32, f"dtype={a.dtype}"
        # StorageView.device reports a plain string ("cpu"/"cuda"), not the enum.
        assert a.device == "cpu", f"device={a.device!r}"
        if ct2.get_cuda_device_count() > 0:
            g = a.to_device(ct2.Device.cuda)
            assert g.device == "cuda", f"device={g.device!r}"
            back = g.to_device(ct2.Device.cpu)
            assert back.device == "cpu", f"device={back.device!r}"
            assert list(back.shape) == [3, 4]
    check("StorageView basics (from_array/shape/dtype/device roundtrip)", _storage_view)

    def _whisper_iface():
        from ctranslate2.models import Whisper
        for m in ("encode", "generate", "detect_language", "align",
                  "unload_model", "load_model"):
            assert hasattr(Whisper, m), f"Whisper.{m} missing"
        for p in ("is_multilingual", "n_mels", "num_languages", "device",
                  "compute_type"):
            assert hasattr(Whisper, p), f"Whisper.{p} missing"
    check("Whisper interface (encode/generate/detect_language/align)", _whisper_iface)

    def _translator_gen():
        # Classes must be instantiable as types (no model load here).
        assert callable(ct2.Translator)
        assert callable(ct2.Generator)
    check("Translator/Generator types", _translator_gen)

    if FAILURES:
        print(f"API surface test: FAIL ({len(FAILURES)})")
        return 1
    print("API surface test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())