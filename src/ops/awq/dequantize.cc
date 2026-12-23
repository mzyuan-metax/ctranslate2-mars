#include <ctranslate2/ops/awq/dequantize_awq.h>

#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    DequantizeAwq::DequantizeAwq() = default;

    void DequantizeAwq::operator()(const StorageView& input,
                    const StorageView& scale,
                    const StorageView& zeros,
                    StorageView& output) const{
      PROFILE("Dequantize Awq");

      if (input.dtype() != DataType::INT32 && output.dtype() != DataType::FLOAT16)
        throw std::invalid_argument("Awq dequantization is only supported for int32 input and float16 output");
      if (input.device() == Device::CPU)
        throw std::invalid_argument("Awq dequantization is only supported on GPU");

      // dequantize_gpu.cu is portable on Mars (lop3.b32 -> C bitwise,
      // sub/fma.f16x2 -> __hsub2/__hfma2), so the dispatch is available even
      // without the fused PTX tensor-core kernels (CT2_WITHOUT_AWQ_GPU).
      DEVICE_DISPATCH(input.device(), (dequantize<D, int, float16_t>(input, scale, zeros, output)));
    }
  }
}
