// csrc/src/rmsnorm.cu
//
// RMSNorm:  y[i, j] = x[i, j] / sqrt(mean_j(x[i,:]^2) + eps) * gain[j]
//
// One block per row, one pass to compute the mean-of-squares using a
// warp-shuffle block reduction, one pass to write y. rely on the standard
// `block_reduce<float, SumOp>`. Vectorized by `float4`.

#include "common.cuh"
#include "reduce.cuh"

namespace gks {

namespace {

constexpr int kThreads = 256;
constexpr int kVec = 4;

__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gain,  // may be null
    float* __restrict__ y,
    int rows, int cols, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * cols;
    float* yr = y + row * cols;

    float ss = 0.0f;
    int colsVec = cols / kVec;
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }

    __shared__ float scratch[kThreads / kWarp];
    float total = block_reduce<float>(ss, scratch, kThreads / kWarp, SumOp{});

    float rms = rsqrtf(total / (float)cols + eps);

    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        float4 g;
        if (gain) {
            g = reinterpret_cast<const float4*>(gain)[i];
        } else {
            g = {1.0f, 1.0f, 1.0f, 1.0f};
        }
        float4 out;
        out.x = v.x * rms * g.x;
        out.y = v.y * rms * g.y;
        out.z = v.z * rms * g.z;
        out.w = v.w * rms * g.w;
        reinterpret_cast<float4*>(yr)[i] = out;
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        float g = gain ? gain[i] : 1.0f;
        yr[i] = xr[i] * rms * g;
    }
}

}  // namespace

void launch_rmsnorm(
    const float* x, const float* gain, float* y,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    dim3 block(kThreads);
    dim3 grid(rows);
    rmsnorm_kernel<<<grid, block, 0, stream>>>(x, gain, y, rows, cols, eps);
    GKS_CHECK_LAUNCH();
}

}  // namespace gks
