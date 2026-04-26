// csrc/src/fused_softmax_rmsnorm.cu
//
// Fused: y = softmax( rmsnorm(x, gain, eps) ) along the last axis.
//
// The naive composition does three full reads of x (one for sum-of-squares,
// one to compute the normalised value & its max for softmax, one for the
// exp/normaliser pass), plus one HBM round-trip through the rmsnorm output.
//
//   pass 1: reduce sum(x^2)             -> rms
//   pass 2: reduce max(x*rms*gain) and  -> (m, l) for online softmax,
//           sum(exp(... - m))              over the *normalised* value
//   pass 3: write exp(... - m) / l
//
// never materialise the rmsnorm output to HBM and never re-read x for
// the third pass — passes 2 and 3 both recompute `x * rms * gain` from the
// raw row, which is cheaper than an extra HBM round-trip on memory-bound
// kernels (and matters for shapes where `cols` doesn't fit in L2).

#include "common.cuh"
#include "reduce.cuh"

namespace gks {

namespace {

constexpr int kThreads = 256;
constexpr int kVec = 4;

struct State { float m; float l; };

GKS_DEVICE State combine(State a, State b) {
    float m = fmaxf(a.m, b.m);
    float l = a.l * __expf(a.m - m) + b.l * __expf(b.m - m);
    return {m, l};
}

__global__ void fused_softmax_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gain,  // may be null
    float* __restrict__ y,
    int rows, int cols, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * cols;
    float* yr = y + row * cols;

    int colsVec = cols / kVec;

    // ---- Pass 1: sum of squares.
    float ss = 0.0f;
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }

    __shared__ float scratch_f[kThreads / kWarp];
    float total = block_reduce<float>(ss, scratch_f, kThreads / kWarp, SumOp{});
    float rms = rsqrtf(total / (float)cols + eps);

    // ---- Pass 2: online (max, sum-exp) over the normalised value.
    State s{-INFINITY, 0.0f};
    auto take = [&](float xv, float gv) {
        float n = xv * rms * gv;
        float new_m = fmaxf(s.m, n);
        s.l = s.l * __expf(s.m - new_m) + __expf(n - new_m);
        s.m = new_m;
    };
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        float4 g = gain ? reinterpret_cast<const float4*>(gain)[i] : float4{1, 1, 1, 1};
        take(v.x, g.x);
        take(v.y, g.y);
        take(v.z, g.z);
        take(v.w, g.w);
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        float g = gain ? gain[i] : 1.0f;
        take(xr[i], g);
    }

    // Block reduction over State.
    __shared__ State scratch_s[kThreads / kWarp];
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        State o;
        o.m = __shfl_xor_sync(kFullMask, s.m, offset);
        o.l = __shfl_xor_sync(kFullMask, s.l, offset);
        s = combine(s, o);
    }
    int lane = threadIdx.x & (kWarp - 1);
    int warp = threadIdx.x / kWarp;
    if (lane == 0) scratch_s[warp] = s;
    __syncthreads();
    if (warp == 0) {
        constexpr int W = kThreads / kWarp;
        s = (lane < W) ? scratch_s[lane] : State{-INFINITY, 0.0f};
        #pragma unroll
        for (int offset = W / 2; offset > 0; offset >>= 1) {
            State o;
            o.m = __shfl_xor_sync(kFullMask, s.m, offset);
            o.l = __shfl_xor_sync(kFullMask, s.l, offset);
            s = combine(s, o);
        }
        if (lane == 0) scratch_s[0] = s;
    }
    __syncthreads();
    State rs = scratch_s[0];
    float inv_l = 1.0f / rs.l;

    // ---- Pass 3: write y.
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        float4 g = gain ? reinterpret_cast<const float4*>(gain)[i] : float4{1, 1, 1, 1};
        float4 out;
        out.x = __expf(v.x * rms * g.x - rs.m) * inv_l;
        out.y = __expf(v.y * rms * g.y - rs.m) * inv_l;
        out.z = __expf(v.z * rms * g.z - rs.m) * inv_l;
        out.w = __expf(v.w * rms * g.w - rs.m) * inv_l;
        reinterpret_cast<float4*>(yr)[i] = out;
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        float g = gain ? gain[i] : 1.0f;
        yr[i] = __expf(xr[i] * rms * g - rs.m) * inv_l;
    }
}

}  // namespace

void launch_fused_softmax_rmsnorm(
    const float* x, const float* gain, float* y,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    dim3 block(kThreads);
    dim3 grid(rows);
    fused_softmax_rmsnorm_kernel<<<grid, block, 0, stream>>>(x, gain, y, rows, cols, eps);
    GKS_CHECK_LAUNCH();
}

}  // namespace gks
