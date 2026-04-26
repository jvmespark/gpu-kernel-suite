// csrc/include/launch.h

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace gks {

// SGEMM: C[M,N] = A[M,K] @ B[K,N]. Row-major, all FP32.
void launch_sgemm_tiled(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    cudaStream_t stream);

// WMMA SGEMM: same shape, FP16 inputs and FP32 accumulator/output.
void launch_sgemm_wmma(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    cudaStream_t stream);

// Online softmax along the last axis. x: [rows, cols], y: [rows, cols].
void launch_softmax(
    const float* x, float* y,
    int rows, int cols,
    cudaStream_t stream);

// RMSNorm along the last axis with optional gain.
//   y = x / sqrt(mean(x*x) + eps) * gain
void launch_rmsnorm(
    const float* x, const float* gain, float* y,
    int rows, int cols, float eps,
    cudaStream_t stream);

// Fused: y = softmax(rmsnorm(x, gain, eps)) along last axis.
void launch_fused_softmax_rmsnorm(
    const float* x, const float* gain, float* y,
    int rows, int cols, float eps,
    cudaStream_t stream);

// FlashAttention v1 forward, FP16 Q/K/V, FP16 O, FP32 lse.
//   Q, K, V: [B, H, S, D]
//   O: [B, H, S, D]
//   lse: [B, H, S]
void launch_flash_attention_fwd(
    const __half* Q, const __half* K, const __half* V,
    __half* O, float* lse,
    int B, int H, int S, int D,
    float softmax_scale, bool causal,
    cudaStream_t stream);

// Per-row symmetric INT8 quantization.
//   y[i,j] = round(x[i,j] / scale[i]) clipped to [-127, 127]
//   scale[i] = max(|x[i,:]|) / 127
void launch_quantize_per_row(
    const float* x, int8_t* y, float* scale,
    int rows, int cols,
    cudaStream_t stream);

// Inverse: y[i,j] = x[i,j] * scale[i].
void launch_dequantize_per_row(
    const int8_t* x, const float* scale, float* y,
    int rows, int cols,
    cudaStream_t stream);

}  // namespace gks
