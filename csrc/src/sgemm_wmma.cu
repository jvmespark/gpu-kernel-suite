// csrc/src/sgemm_wmma.cu
//
// FP16-input / FP32-accumulate GEMM using `nvcuda::wmma`. The block tile is
// 128×128, decomposed as a grid of 8×8 WMMA fragments of size 16×16. Each
// warp owns a 64×32 chunk (2 fragments wide × 4 fragments tall in the
// 4-warps-per-block layout).
//
// Memory layout details:
//   - smemA: [BM][BK]   (row-major fp16, BK = 32)
//   - smemB: [BK][BN]   (row-major fp16).
//     declare matrix_b as col_major
//     so each WMMA fragment reads the column-stride of BN,
//     which matches row-major storage of [BK][BN].
//   - Pad each 16-row chunk by 8 fp16s (= 16B = 1 wmma::ldmatrix swizzle
//     unit) to break the 32-bank conflict pattern when 4 warps issue
//     ldmatrix at the same K.

#include "common.cuh"
#include "wmma_utils.cuh"
#include "cp_async.cuh"

namespace gks {

namespace {

using namespace wmma_utils;

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;

constexpr int kWarpsM = 2;
constexpr int kWarpsN = 2;
constexpr int kWarpsPerBlock = kWarpsM * kWarpsN;     // 4
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32; // 128

constexpr int kFragsM = BM / (kWarpsM * kWmmaM);  // 4
constexpr int kFragsN = BN / (kWarpsN * kWmmaN);  // 4
constexpr int kFragsK = BK / kWmmaK;              // 2

constexpr int kPadA = 8;  // half-elements of padding in BK
constexpr int kPadB = 8;  // half-elements of padding in BN

__global__ void sgemm_wmma_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ __half smemA[BM][BK + kPadA];
    __shared__ __half smemB[BK][BN + kPadB];

    const int bx = blockIdx.x;  // tile col (over N)
    const int by = blockIdx.y;  // tile row (over M)
    const int warpId = threadIdx.x / 32;
    const int laneId = threadIdx.x % 32;
    const int warpRow = warpId / kWarpsN;
    const int warpCol = warpId % kWarpsN;

    // Per-warp accumulator fragments.
    FragC acc[kFragsM][kFragsN];
    #pragma unroll
    for (int i = 0; i < kFragsM; ++i)
        #pragma unroll
        for (int j = 0; j < kFragsN; ++j) fill_zero(acc[i][j]);

    // Cooperative loaders. With 128 threads, each thread moves 16B = 8 fp16
    // per shared tile. smemA has BM*BK = 128*32 = 4096 fp16 = 512 vec8s,
    // so each thread loads 4 vec8s per A tile. smemB has BK*BN = 32*128 =
    // 4096 fp16 → 4 vec8s per thread.
    auto load_tile_A = [&](int kStart) {
        constexpr int kVecsPerTile = (BM * BK) / 8;
        constexpr int kVecsPerThread = kVecsPerTile / kThreadsPerBlock;
        #pragma unroll
        for (int i = 0; i < kVecsPerThread; ++i) {
            int vec = threadIdx.x + i * kThreadsPerBlock;
            int r = vec / (BK / 8);
            int c = (vec % (BK / 8)) * 8;
            int gr = by * BM + r;
            int gc = kStart + c;
            if (gr < M && gc + 8 <= K) {
                cp_async_16B(&smemA[r][c], &A[gr * K + gc]);
            } else {
                __half tmp[8] = {};
                if (gr < M) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (gc + t < K) tmp[t] = A[gr * K + gc + t];
                    }
                }
                *reinterpret_cast<float4*>(&smemA[r][c]) =
                    *reinterpret_cast<float4*>(&tmp[0]);
            }
        }
    };

    auto load_tile_B = [&](int kStart) {
        constexpr int kVecsPerTile = (BK * BN) / 8;
        constexpr int kVecsPerThread = kVecsPerTile / kThreadsPerBlock;
        #pragma unroll
        for (int i = 0; i < kVecsPerThread; ++i) {
            int vec = threadIdx.x + i * kThreadsPerBlock;
            int r = vec / (BN / 8);
            int c = (vec % (BN / 8)) * 8;
            int gr = kStart + r;
            int gc = bx * BN + c;
            if (gr < K && gc + 8 <= N) {
                cp_async_16B(&smemB[r][c], &B[gr * N + gc]);
            } else {
                __half tmp[8] = {};
                if (gr < K) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (gc + t < N) tmp[t] = B[gr * N + gc + t];
                    }
                }
                *reinterpret_cast<float4*>(&smemB[r][c]) =
                    *reinterpret_cast<float4*>(&tmp[0]);
            }
        }
    };

    int numTilesK = (K + BK - 1) / BK;

    // Prologue.
    load_tile_A(0);
    load_tile_B(0);
    cp_async_commit();

    for (int kt = 0; kt < numTilesK; ++kt) {
        if (kt + 1 < numTilesK) {
            load_tile_A((kt + 1) * BK);
            load_tile_B((kt + 1) * BK);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // 8x8 wmma matmul on the current tile.
        FragA fragA[kFragsM];
        FragB fragB[kFragsN];

        #pragma unroll
        for (int kf = 0; kf < kFragsK; ++kf) {
            // Load the 16×16 A fragments owned by this warp's row group.
            #pragma unroll
            for (int i = 0; i < kFragsM; ++i) {
                int row = warpRow * kFragsM * kWmmaM + i * kWmmaM;
                wmma::load_matrix_sync(fragA[i], &smemA[row][kf * kWmmaK], BK + kPadA);
            }
            // Load the 16×16 B fragments owned by this warp's column group.
            #pragma unroll
            for (int j = 0; j < kFragsN; ++j) {
                int col = warpCol * kFragsN * kWmmaN + j * kWmmaN;
                wmma::load_matrix_sync(fragB[j], &smemB[kf * kWmmaK][col], BN + kPadB);
            }
            // FMAs.
            #pragma unroll
            for (int i = 0; i < kFragsM; ++i)
                #pragma unroll
                for (int j = 0; j < kFragsN; ++j)
                    mma(acc[i][j], fragA[i], fragB[j]);
        }
        __syncthreads();
    }

    // Store fragments back to C[M,N].
    #pragma unroll
    for (int i = 0; i < kFragsM; ++i) {
        #pragma unroll
        for (int j = 0; j < kFragsN; ++j) {
            int row = by * BM + warpRow * kFragsM * kWmmaM + i * kWmmaM;
            int col = bx * BN + warpCol * kFragsN * kWmmaN + j * kWmmaN;
            // wmma::store_matrix_sync handles partial tiles only via stride;
            // guarantees the launch grid covers all of C and rely on the
            // caller to zero pad shapes that aren't multiples of 16.
            if (row + kWmmaM <= M && col + kWmmaN <= N) {
                wmma::store_matrix_sync(&C[row * N + col], acc[i][j], N, wmma::mem_row_major);
            } else {
                // Slow path: stage to shared, copy with bounds check.
                __shared__ float tile[kWmmaM][kWmmaN];
                wmma::store_matrix_sync(&tile[0][0], acc[i][j], kWmmaN, wmma::mem_row_major);
                __syncthreads();
                if (laneId < kWmmaM) {
                    int r = row + laneId;
                    if (r < M) {
                        for (int x = 0; x < kWmmaN; ++x) {
                            int c = col + x;
                            if (c < N) C[r * N + c] = tile[laneId][x];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

}  // namespace

void launch_sgemm_wmma(
    const __half* A, const __half* B, float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    dim3 block(kThreadsPerBlock);
    dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
    sgemm_wmma_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    GKS_CHECK_LAUNCH();
}

}  // namespace gks
