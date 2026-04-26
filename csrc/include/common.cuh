// csrc/include/common.cuh
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>

// Compile-time switch to disable inline assembly paths during host-only static
// analysis. kernels are still launchable, just with lower throughput.
#ifndef GKS_DEVICE
#define GKS_DEVICE __device__ __forceinline__
#endif
#ifndef GKS_HOST_DEVICE
#define GKS_HOST_DEVICE __host__ __device__ __forceinline__
#endif

namespace gks {

// error handling
#define GKS_CUDA_CHECK(expr)                                                  \
    do {                                                                      \
        cudaError_t _e = (expr);                                              \
        if (_e != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",              \
                         #expr, __FILE__, __LINE__, cudaGetErrorString(_e));  \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

#define GKS_CHECK_LAUNCH() GKS_CUDA_CHECK(cudaPeekAtLastError())

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
GKS_HOST_DEVICE constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

GKS_HOST_DEVICE constexpr int round_up(int a, int b) { return ceil_div(a, b) * b; }

// CUDA `assume_aligned`-style hint for the compiler.
#define GKS_ASSUME_ALIGNED(p, n) __builtin_assume_aligned((p), (n))

// Convenience aliases.
using fp16 = __half;
using fp16x2 = __half2;

// todo: add constant: 1/sqrt(2pi) and similar
}  // namespace gks
