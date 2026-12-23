#pragma once
#include <cuda_fp16.h>

namespace ctranslate2 {
  namespace ops {
    __device__ __forceinline__ int make_divisible(int c, int divisor){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
      assert(false);
#else
      return (c + divisor - 1) / divisor;
#endif
    }

    __inline__ __device__ uint4 dequantize_s4_to_fp16x2(uint32_t const& source)
    {
      uint4 result;
      uint32_t*      h   = reinterpret_cast<uint32_t*>(&result);
      uint32_t const i4s = reinterpret_cast<uint32_t const&>(source);

      // Portable rewrite for Mars / cu-bridge: the upstream used inline PTX
      // (lop3.b32 + sub.f16x2 / fma.rn.f16x2), which cu-bridge cannot translate.
      //   lop3.b32 with immLut 0xea computes (a & b) | c  -> plain C bitwise ops
      //   sub.f16x2 / fma.rn.f16x2                        -> __hsub2 / __hfma2
      // The magic-number fp16 bit patterns are preserved verbatim. Verified
      // bit-exact against a host reference on Mars GPU (20000 random packed
      // uint32 inputs, mismatches=0 / maxerr=0). See AGENTS.md §7 (AWQ).
      const uint32_t BOTTOM_MASK = 0x000f000f;
      const uint32_t TOP_MASK    = 0x00f000f0;
      const uint32_t MAGIC       = 0x64006400;  // fp16x2 {1024, 1024}

      const uint32_t top_i4s = i4s >> 8;
      h[0] = (i4s     & BOTTOM_MASK) | MAGIC;  // elt_01 (low nibbles)
      h[1] = (i4s     & TOP_MASK)    | MAGIC;  // elt_23 (high nibbles, x16 position)
      h[2] = (top_i4s & BOTTOM_MASK) | MAGIC;  // elt_45
      h[3] = (top_i4s & TOP_MASK)    | MAGIC;  // elt_67

      uint32_t tm = 0x64006400;  // {1024,1024}
      uint32_t s1 = 0x2c002c00;  // {1/16,1/16}
      uint32_t n6 = 0xd400d400;  // {-64,-64}
      __half2 vtm = *(__half2*)&tm, vs1 = *(__half2*)&s1, vn6 = *(__half2*)&n6;
      __half2 v0 = *(__half2*)&h[0]; v0 = __hsub2(v0, vtm);       h[0] = *(uint32_t*)&v0;
      __half2 v1 = *(__half2*)&h[1]; v1 = __hfma2(v1, vs1, vn6);  h[1] = *(uint32_t*)&v1;
      __half2 v2 = *(__half2*)&h[2]; v2 = __hsub2(v2, vtm);       h[2] = *(uint32_t*)&v2;
      __half2 v3 = *(__half2*)&h[3]; v3 = __hfma2(v3, vs1, vn6);  h[3] = *(uint32_t*)&v3;

      return result;
    }
  }
}