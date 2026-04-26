// csrc/include/reduce.cuh
//
// Warp- and block-level reductions implemented with `__shfl_xor_sync`.
// use butterfly XOR shuffles rather than down-shuffles so every lane ends
// up with the reduced value (no `__shfl_sync(..., 0)` broadcast at the end.
//
// with `mask = warpSize/2, .., 1` and lane-wise XOR, after
// `log2(warpSize)` rounds every lane has the full reduction.
// Down-shuffles only deliver the result to lane 0.

#pragma once

#include "common.cuh"

namespace gks {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;

template <typename T>
GKS_DEVICE T warp_sum(T x) {
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(kFullMask, x, offset);
    }
    return x;
}

template <typename T>
GKS_DEVICE T warp_max(T x) {
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        T y = __shfl_xor_sync(kFullMask, x, offset);
        x = x > y ? x : y;
    }
    return x;
}

template <typename T, typename Op>
GKS_DEVICE T block_reduce(T x, T* smem, int num_warps, Op op) {
    int lane = threadIdx.x & (kWarp - 1);
    int warp = threadIdx.x / kWarp;

    // Intra-warp reduce.
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        T y = __shfl_xor_sync(kFullMask, x, offset);
        x = op(x, y);
    }
    if (lane == 0) smem[warp] = x;
    __syncthreads();

    // Warp 0 reduces the per-warp partials.
    if (warp == 0) {
        x = (lane < num_warps) ? smem[lane] : T{};
        #pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
            T y = __shfl_xor_sync(kFullMask, x, offset);
            x = op(x, y);
        }
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

struct SumOp { template <typename T> GKS_DEVICE T operator()(T a, T b) const { return a + b; } };
struct MaxOp { template <typename T> GKS_DEVICE T operator()(T a, T b) const { return a > b ? a : b; } };

}  // namespace gks
