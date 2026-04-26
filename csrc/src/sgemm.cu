// csrc/src/sgemm.cu
//
// Tiled FP32 SGEMM with:
//   - 128×128 block tiles, 8×8 register tiles per thread (256 threads/block)
//   - Double-buffered global -> shared via `cp.async.cg.shared.global` (16B)
//   - Padded shared layout `[BM][BK+pad]` to avoid bank conflicts
//   - `float4` vectorized stores into C
//
// Numerical layout:
//   A is [M,K] row-major. load the K-tile into smemA as [BM,BK].
//   B is [K,N] row-major. load the K-tile into smemB as [BK,BN].
//   So thread (i,j) accumulates C[i,j] = sum_k A[i,k]*B[k,j].
//
// The pad of +4 floats on smemA's K dimension breaks the bank-conflict
// pattern that arises when 32 threads all read the same shared row at
// stride BK. deliberately pad the row, not the column, to keep
// vectorized 4-float loads aligned.

#include "common.cuh"
#include "cp_async.cuh"

namespace gks {

namespace {

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;   // rows per thread
constexpr int TN = 8;   // cols per thread
constexpr int TX = BN / TN;  // 16
constexpr int TY = BM / TM;  // 16
constexpr int kThreads = TX * TY;  // 256
constexpr int kPad = 4;            // bank-conflict break for fp32

static_assert(kThreads == 256, "this kernel is tuned for 256 threads/block");

__global__ void sgemm_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    // Double-buffered shared memory.
    __shared__ float smemA[2][BM][BK + kPad];
    __shared__ float smemB[2][BK][BN + kPad];

    const int bx = blockIdx.x;          // tile column
    const int by = blockIdx.y;          // tile row
    const int tid = threadIdx.y * TX + threadIdx.x;

    // Each thread writes one TM×TN sub-tile of C.
    const int row0 = by * BM + threadIdx.y * TM;
    const int col0 = bx * BN + threadIdx.x * TN;

    // Cooperative loaders. use 16-byte (4-float) cp.async per thread.
    // smemA tile is BM*BK = 128*16 = 2048 floats = 512 float4s.
    // With 256 threads, each loads 2 float4s per A tile.
    // smemB tile is BK*BN = 16*128 = 2048 floats, also 2 float4s per thread.
    constexpr int kVecsA = (BM * BK) / 4;
    constexpr int kVecsB = (BK * BN) / 4;
    constexpr int kVecsAPerThread = kVecsA / kThreads;  // 2
    constexpr int kVecsBPerThread = kVecsB / kThreads;  // 2

    auto load_tile_A = [&](int stage, int kStart) {
        #pragma unroll
        for (int i = 0; i < kVecsAPerThread; ++i) {
            int vec = tid + i * kThreads;
            int r = vec / (BK / 4);
            int c = (vec % (BK / 4)) * 4;
            int gr = by * BM + r;
            int gc = kStart + c;
            const float* gptr = (gr < M && gc < K) ? &A[gr * K + gc] : nullptr;
            float4 zero = {0.f, 0.f, 0.f, 0.f};
            // For boundary tiles we fall back to a synchronous masked store.
            if (gptr && gc + 4 <= K) {
                cp_async_16B(&smemA[stage][r][c], gptr);
            } else {
                float4 tmp = zero;
                if (gr < M) {
                    if (gc + 0 < K) tmp.x = A[gr * K + gc + 0];
                    if (gc + 1 < K) tmp.y = A[gr * K + gc + 1];
                    if (gc + 2 < K) tmp.z = A[gr * K + gc + 2];
                    if (gc + 3 < K) tmp.w = A[gr * K + gc + 3];
                }
                *reinterpret_cast<float4*>(&smemA[stage][r][c]) = tmp;
            }
        }
    };

    auto load_tile_B = [&](int stage, int kStart) {
        #pragma unroll
        for (int i = 0; i < kVecsBPerThread; ++i) {
            int vec = tid + i * kThreads;
            int r = vec / (BN / 4);
            int c = (vec % (BN / 4)) * 4;
            int gr = kStart + r;
            int gc = bx * BN + c;
            const float* gptr = (gr < K && gc + 4 <= N) ? &B[gr * N + gc] : nullptr;
            if (gptr) {
                cp_async_16B(&smemB[stage][r][c], gptr);
            } else {
                float4 tmp = {0.f, 0.f, 0.f, 0.f};
                if (gr < K) {
                    if (gc + 0 < N) tmp.x = B[gr * N + gc + 0];
                    if (gc + 1 < N) tmp.y = B[gr * N + gc + 1];
                    if (gc + 2 < N) tmp.z = B[gr * N + gc + 2];
                    if (gc + 3 < N) tmp.w = B[gr * N + gc + 3];
                }
                *reinterpret_cast<float4*>(&smemB[stage][r][c]) = tmp;
            }
        }
    };

    // Per-thread register accumulator C[TM][TN] and operand caches.
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    float regA[TM];
    float regB[TN];

    int stage = 0;
    int numTilesK = (K + BK - 1) / BK;

    // Prologue: fire off the first tile load.
    load_tile_A(stage, 0);
    load_tile_B(stage, 0);
    cp_async_commit();

    for (int kt = 0; kt < numTilesK; ++kt) {
        int next = stage ^ 1;

        // Issue the next tile's loads while the current one is being consumed.
        if (kt + 1 < numTilesK) {
            load_tile_A(next, (kt + 1) * BK);
            load_tile_B(next, (kt + 1) * BK);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Compute on `stage`.
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            // Load into registers.
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                regA[i] = smemA[stage][threadIdx.y * TM + i][kk];
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                regB[j] = smemB[stage][kk][threadIdx.x * TN + j];

            // Outer product accumulate.
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += regA[i] * regB[j];
        }

        stage = next;
    }

    // Epilogue: vectorized writes.
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = row0 + i;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int c = col0 + j;
            if (c + 4 <= N) {
                float4 v = {acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]};
                *reinterpret_cast<float4*>(&C[r * N + c]) = v;
            } else {
                if (c + 0 < N) C[r * N + c + 0] = acc[i][j + 0];
                if (c + 1 < N) C[r * N + c + 1] = acc[i][j + 1];
                if (c + 2 < N) C[r * N + c + 2] = acc[i][j + 2];
                if (c + 3 < N) C[r * N + c + 3] = acc[i][j + 3];
            }
        }
    }
}

}

void launch_sgemm_tiled(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    dim3 block(TX, TY);
    dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
    sgemm_tiled_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    GKS_CHECK_LAUNCH();
}

}  // namespace gks
