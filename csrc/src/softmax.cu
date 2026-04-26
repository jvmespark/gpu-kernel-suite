// csrc/src/softmax.cu
//
// One-pass "online softmax" (Milakov & Gimelshein, 2018) along the last axis.
// One block per row. Each thread strides through the row in chunks of 4
// (vectorized), tracking a running (max, normalizer) pair. After the per-thread
// pass, do a block reduction over the (m, l) state, then a second pass to
// write y = exp(x - m) / l.
//
// The online update is:
//   new_m = max(m, x)
//   new_l = l * exp(m - new_m) + exp(x - new_m)
// which is associative across thread partials:
//   m_ab = max(m_a, m_b)
//   l_ab = l_a * exp(m_a - m_ab) + l_b * exp(m_b - m_ab)
//
// use 256 threads/block (8 warps) so block_reduce uses 8 fp32 scratch slots.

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

__global__ void softmax_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * cols;
    float* yr = y + row * cols;

    State s{-INFINITY, 0.0f};

    // Pass 1: compute (m, l) over the row, vectorized by 4.
    int colsVec = cols / kVec;
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float xv = (&v.x)[t];
            float new_m = fmaxf(s.m, xv);
            s.l = s.l * __expf(s.m - new_m) + __expf(xv - new_m);
            s.m = new_m;
        }
    }
    // Tail.
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        float xv = xr[i];
        float new_m = fmaxf(s.m, xv);
        s.l = s.l * __expf(s.m - new_m) + __expf(xv - new_m);
        s.m = new_m;
    }

    // Block reduction over State. can't use block_reduce<>() directly
    // because combine() isn't a binary op of the same type as a single value;
    // do the warp reduction manually with shfl_xor on (m, l).
    __shared__ State scratch[kThreads / kWarp];

    // Warp-level reduction.
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        State o;
        o.m = __shfl_xor_sync(kFullMask, s.m, offset);
        o.l = __shfl_xor_sync(kFullMask, s.l, offset);
        s = combine(s, o);
    }
    int lane = threadIdx.x & (kWarp - 1);
    int warp = threadIdx.x / kWarp;
    if (lane == 0) scratch[warp] = s;
    __syncthreads();

    // First warp reduces warp-partials.
    if (warp == 0) {
        constexpr int W = kThreads / kWarp;
        s = (lane < W) ? scratch[lane] : State{-INFINITY, 0.0f};
        #pragma unroll
        for (int offset = W / 2; offset > 0; offset >>= 1) {
            State o;
            o.m = __shfl_xor_sync(kFullMask, s.m, offset);
            o.l = __shfl_xor_sync(kFullMask, s.l, offset);
            s = combine(s, o);
        }
        if (lane == 0) scratch[0] = s;
    }
    __syncthreads();
    State row_state = scratch[0];

    float inv_l = 1.0f / row_state.l;

    // Pass 2: write y = exp(x - m) / l.
    for (int i = threadIdx.x; i < colsVec; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(xr)[i];
        float4 out;
        out.x = __expf(v.x - row_state.m) * inv_l;
        out.y = __expf(v.y - row_state.m) * inv_l;
        out.z = __expf(v.z - row_state.m) * inv_l;
        out.w = __expf(v.w - row_state.m) * inv_l;
        reinterpret_cast<float4*>(yr)[i] = out;
    }
    for (int i = colsVec * kVec + threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = __expf(xr[i] - row_state.m) * inv_l;
    }
}

}

void launch_softmax(
    const float* x, float* y,
    int rows, int cols,
    cudaStream_t stream)
{
    dim3 block(kThreads);
    dim3 grid(rows);
    softmax_kernel<<<grid, block, 0, stream>>>(x, y, rows, cols);
    GKS_CHECK_LAUNCH();
}

}  // namespace gks
