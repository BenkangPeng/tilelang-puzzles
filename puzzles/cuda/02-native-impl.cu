// Naive TL Implementation: 
// 2026-11-28 12:39:25  [TileLang:tilelang.jit.kernel:INFO] (kernel.py:137): TileLang begins to compile kernel `tl_mul_relu_1d` with `out_idx=[-1]`
// 2026-11-28 12:39:26  [TileLang:tilelang.jit.kernel:INFO] (kernel.py:145): TileLang completes to compile kernel `tl_mul_relu_1d`
#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif
// N = 1024 * 4096 , BLOCK_N = 1024
// 4096 threadblocks, 256 threads; 
// each threadblock process 1024 elements,
// each thread process 4 elements.
extern "C" __global__ void tl_mul_relu_1d_kernel(const half_t* __restrict__ A, const half_t* __restrict__ B, half_t* __restrict__ C);
extern "C" __global__ void __launch_bounds__(256, 1) tl_mul_relu_1d_kernel(const half_t* __restrict__ A, const half_t* __restrict__ B, half_t* __restrict__ C) {
  for (int vec_s = 0; vec_s < 4; ++vec_s) {
    half_t mul_ = (A[(((((int)blockIdx.x) * 1024) + (((int)threadIdx.x) * 4)) + vec_s)] * B[(((((int)blockIdx.x) * 1024) + (((int)threadIdx.x) * 4)) + vec_s)]);
    half_t condval;
    if ((half_t(0x0p+0f/*0.000000e+00*/) < mul_)) {
      condval = mul_;
    } else {
      condval = half_t(0x0p+0f/*0.000000e+00*/);
    }
    C[(((((int)blockIdx.x) * 1024) + (((int)threadIdx.x) * 4)) + vec_s)] = condval;
  }
}