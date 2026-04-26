// csrc/src/quantize.cu
//
// Per-row symmetric INT8 quantization.
//
//   pass 1: rowwise reduce |x| -> absmax  (block-stride, warp-shuffle reduce)
//   pass 2: scale = absmax / 127, write y = round(x / scale) clipped to int8
//
// do both passes in the same kernel (one block per row) since the data thats
// needed in pass 2 is already in cache after pass 1 for any reasonable cols.
// Vectorization is `float4` for the load and `char4`/`int8x4` for the store.

#include "common.cuh"
#include "reduce.cuh"

namespace gks {

namespace {

constexpr int kThreads = 256;
constexpr int kVec = 4;

__global__ void quantize_per_row_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ y,
    float* __restrict__ scale,
    int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * cols;
    int8_t* yr = y + row * cols;

    int colsVec = cols / kVec;

    // Pass 1: absmax over the row.
    float amax = 0.0f;
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                  fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(xr[i]));
    }
    __shared__ float scratch[kThreads / kWarp];
    float row_amax = block_reduce<float>(amax, scratch, kThreads / kWarp, MaxOp{});

    // Symmetric scale, with a tiny floor so we never divide by zero.
    float s = fmaxf(row_amax / 127.0f, 1e-12f);
    float inv_s = 1.0f / s;
    if (threadIdx.x == 0) scale[row] = s;

    // Pass 2: quantize.
    auto quant = [&](float v) -> int8_t {
        float q = roundf(v * inv_s);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        return (int8_t)q;
    };

    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        char4 out;
        out.x = quant(v.x);
        out.y = quant(v.y);
        out.z = quant(v.z);
        out.w = quant(v.w);
        reinterpret_cast<char4*>(yr)[i] = out;
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = quant(xr[i]);
    }
}

__global__ void dequantize_per_row_kernel(
    const int8_t* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ y,
    int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    float s = scale[row];
    const int8_t* xr = x + row * cols;
    float* yr = y + row * cols;

    int colsVec = cols / kVec;
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        char4 v = reinterpret_cast<const char4*>(xr)[i];
        float4 out;
        out.x = (float)v.x * s;
        out.y = (float)v.y * s;
        out.z = (float)v.z * s;
        out.w = (float)v.w * s;
        reinterpret_cast<float4*>(yr)[i] = out;
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = (float)xr[i] * s;
    }
}

}  // namespace

void launch_quantize_per_row(
    const float* x, int8_t* y, float* scale,
    int rows, int cols,
    cudaStream_t stream)
{
    dim3 block(kThreads);
    dim3 grid(rows);
    quantize_per_row_kernel<<<grid, block, 0, stream>>>(x, y, scale, rows, cols);
    GKS_CHECK_LAUNCH();
}

void launch_dequantize_per_row(
    const int8_t* x, const float* scale, float* y,
    int rows, int cols,
    cudaStream_t stream)
{
    dim3 block(kThreads);
    dim3 grid(rows);
    dequantize_per_row_kernel<<<grid, block, 0, stream>>>(x, scale, y, rows, cols);
    GKS_CHECK_LAUNCH();
}

}  // namespace gks
