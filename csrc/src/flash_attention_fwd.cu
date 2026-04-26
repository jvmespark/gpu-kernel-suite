// csrc/src/flash_attention_fwd.cu
//
// FlashAttention v1 forward pass.
//
//   Inputs:  Q, K, V  shape [B, H, S, D]   (FP16, row-major in [S, D])
//   Outputs: O        shape [B, H, S, D]   (FP16)
//            lse      shape [B, H, S]      (FP32)
//
// Algorithm (Dao et al., 2022). For one (B, H, query-row) compute O = sum_j softmax(QK^T / sqrt(D))_j * V_j
//
// without materialising the [S, S] attention matrix. tile the K/V sequence
// into BLOCK_N-sized chunks and stream them through shared memory. For each
// chunk j: compute the BLOCK_M * BLOCK_N partial scores S_ij, online-update
// the per-row (m_i, l_i) statistics, rescale the running output O_i, and
// add the new V_j contribution.
//
// Implementation details:
//   - Q is loaded once per CTA into shared memory (BLOCK_M × D).
//   - K and V are streamed in BLOCK_N × D tiles, double-buffered with cp.async.
//   - S = Q @ K^T is computed in FP32 in registers using a per-thread-tile accumulator
//   - P = exp(S - m) is FP32; PV is FP32 accumulated, written out as FP16.
//   - `causal=true` masks j > i within the K-tile. Whole tiles past the
//     causal frontier are skipped at the loop level.
//
// math for the online update is the standard FlashAttention recurrence:
//
//   m_new = max(m_old, rowmax(S))
//   alpha = exp(m_old - m_new)
//   l_new = alpha * l_old + sum(exp(S - m_new))
//   O_new = alpha * O_old + exp(S - m_new) @ V
//
// At the end normalise: O_i /= l_i, lse_i = m_i + log(l_i).

#include "common.cuh"
#include "cp_async.cuh"

namespace gks {

namespace {

// Tile sizes tuned for D in {64, 128} on Ampere.
constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int kThreads = 128;       // 4 warps
constexpr int kRowsPerThread = BLOCK_M / kThreads;  // 0

// assign one warp per group of 16 query rows: warp w handles rows
// [16*w, 16*w+15] of Q. Inside the warp, lane l handles row offset
// l/2 (for the 16-row block) and column-pair l%2 in the score matrix.
// 4 warps × 16 rows = 64 = BLOCK_M.
constexpr int kRowsPerWarp = BLOCK_M / 4;  // 16
constexpr int kWarps = 4;

template <int D>
__global__ void flash_attention_fwd_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    float* __restrict__ lse,
    int B, int H, int S,
    float softmax_scale, bool causal)
{
    static_assert(D % 8 == 0, "head dim must be a multiple of 8 for vectorized loads");

    const int bh = blockIdx.y;             // batch * head
    const int b = bh / H;
    const int h = bh % H;
    const int q_block = blockIdx.x;        // which BLOCK_M of queries
    const int q_start = q_block * BLOCK_M;
    if (q_start >= S) return;

    const int tid = threadIdx.x;
    const int warpId = tid / 32;
    const int laneId = tid % 32;

    // Pointers for this (b, h) head.
    const int head_stride = S * D;
    const __half* Qh = Q + (b * H + h) * head_stride;
    const __half* Kh = K + (b * H + h) * head_stride;
    const __half* Vh = V + (b * H + h) * head_stride;
          __half* Oh = O + (b * H + h) * head_stride;
          float*  Lh = lse + (b * H + h) * S;

    // Shared memory.
    //   smemQ: BLOCK_M × D
    //   smemK / smemV: BLOCK_N × D  (double-buffered)
    extern __shared__ __half smem_raw[];
    __half* smemQ = smem_raw;
    __half* smemK = smemQ + BLOCK_M * D;
    __half* smemV = smemK + 2 * BLOCK_N * D;  // accounting for double buffer
    // smemK[stage] occupies [stage * BLOCK_N * D, (stage+1) * BLOCK_N * D).

    auto smemK_at = [&](int stage) -> __half* { return smemK + stage * BLOCK_N * D; };
    auto smemV_at = [&](int stage) -> __half* { return smemV + stage * BLOCK_N * D; };

    // ---- Load Q tile once. Vectorized 8-fp16 (16B) loads.
    {
        constexpr int kVecs = (BLOCK_M * D) / 8;
        for (int v = tid; v < kVecs; v += kThreads) {
            int r = v / (D / 8);
            int c = (v % (D / 8)) * 8;
            int gr = q_start + r;
            if (gr < S) {
                cp_async_16B(&smemQ[r * D + c], &Qh[gr * D + c]);
            } else {
                __half zeros[8] = {};
                *reinterpret_cast<float4*>(&smemQ[r * D + c]) =
                    *reinterpret_cast<float4*>(&zeros[0]);
            }
        }
    }

    // Per-thread responsibilities. Each thread owns a single row of the
    // BLOCK_M × BLOCK_N score matrix and a single row of the BLOCK_M × D
    // output, but only kRowsPerWarp / 32 < 1 -- instead have each warp
    // own kRowsPerWarp rows and each lane handle a column-pair of the score
    // matrix for that row, plus a column-pair of the output.
    //
    // Concretely: thread (warpId, laneId) is responsible for
    //   row r_local = warpId * kRowsPerWarp + (laneId / 2)
    //   col-half h  = laneId % 2   (0 or 1, splitting D and BLOCK_N in half)
    //
    // For D=64, BLOCK_N=64: each lane handles 32 cols of S (= half a row)
    // and 32 elements of D (= half a row of O).
    //
    // simply have each thread own a full row but spread
    // across lanes: warp w handles rows [w*16 .. w*16+15], with each row's
    // computation done by 2 cooperating lanes (lanes 2r, 2r+1 own row r).
    //
    // 32 lanes per warp, each lane owns 1 row partial (lane l handles row warp*16 + l/2)
    // and post-reduce across the 2 lanes per row. This wastes a factor of 2 of
    // the lanes' compute but keeps the kernel readable; production would
    // use WMMA tiles instead.

    constexpr int kLanesPerRow = 2;
    constexpr int kColsPerLane = BLOCK_N / kLanesPerRow;  // 32
    constexpr int kDPerLane    = D / kLanesPerRow;        // D/2

    int row_local = warpId * kRowsPerWarp + (laneId / kLanesPerRow);
    int lane_half = laneId % kLanesPerRow;
    int row_global = q_start + row_local;
    bool row_valid = row_global < S;

    // Per-row state: m, l, and the full O[D] in registers.
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i[D / kLanesPerRow];
    #pragma unroll
    for (int d = 0; d < kDPerLane; ++d) o_i[d] = 0.0f;

    // Q row in registers (per-lane half of D).
    float q_i[D / kLanesPerRow];
    #pragma unroll
    for (int d = 0; d < kDPerLane; ++d) {
        q_i[d] = __half2float(smemQ[row_local * D + lane_half * kDPerLane + d]);
    }

    // ---- Stream over K/V blocks.
    int n_blocks = (S + BLOCK_N - 1) / BLOCK_N;

    auto load_kv_tile = [&](int stage, int kStart) {
        constexpr int kVecsK = (BLOCK_N * D) / 8;
        for (int v = tid; v < kVecsK; v += kThreads) {
            int r = v / (D / 8);
            int c = (v % (D / 8)) * 8;
            int gr = kStart + r;
            if (gr < S) {
                cp_async_16B(&smemK_at(stage)[r * D + c], &Kh[gr * D + c]);
                cp_async_16B(&smemV_at(stage)[r * D + c], &Vh[gr * D + c]);
            } else {
                __half zeros[8] = {};
                *reinterpret_cast<float4*>(&smemK_at(stage)[r * D + c]) =
                    *reinterpret_cast<float4*>(&zeros[0]);
                *reinterpret_cast<float4*>(&smemV_at(stage)[r * D + c]) =
                    *reinterpret_cast<float4*>(&zeros[0]);
            }
        }
    };

    // Determine causal upper bound: only K-tiles with kStart <= q_start + BLOCK_M - 1.
    int last_block = causal
        ? (q_start + BLOCK_M - 1) / BLOCK_N + 1
        : n_blocks;
    last_block = last_block < n_blocks ? last_block : n_blocks;

    if (last_block == 0) {
        // No tiles to process (causal with q_start at the very start,
        // shouldn't happen since last_block >= 1 there). Defensive.
        if (row_valid && lane_half == 0) {
            for (int d = 0; d < D; ++d) Oh[row_global * D + d] = __float2half(0.f);
            Lh[row_global] = -INFINITY;
        }
        return;
    }

    int stage = 0;
    load_kv_tile(stage, 0);
    cp_async_commit();

    for (int kt = 0; kt < last_block; ++kt) {
        int next = stage ^ 1;
        int kStart = kt * BLOCK_N;

        if (kt + 1 < last_block) {
            load_kv_tile(next, (kt + 1) * BLOCK_N);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // ---- Compute S_ij for this row: kColsPerLane scores for lane_half.
        float s_local[kColsPerLane];
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) {
            float dot = 0.0f;
            int col = lane_half * kColsPerLane + j;
            #pragma unroll
            for (int d = 0; d < kDPerLane; ++d) {
                float k_v = __half2float(
                    smemK_at(stage)[col * D + lane_half * kDPerLane + d]);
                dot += q_i[d] * k_v;
            }
            s_local[j] = dot;
        }

        // Sum across lane_half (the 2 lanes that share this row) so each
        // lane has the FULL S row partial for its kColsPerLane columns.
        // Wait — actually each lane's columns are disjoint: lane 0 owns
        // columns [0, 32), lane 1 owns [32, 64). So each lane needs the
        // full inner product across D, but its dot computed only half of
        // D. Reduce across the row-pair using shfl_xor with the partner
        // lane (XOR with 1).
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) {
            s_local[j] += __shfl_xor_sync(kFullMask, s_local[j], 1);
            s_local[j] *= softmax_scale;
        }

        // ---- Causal mask within the tile.
        if (causal) {
            #pragma unroll
            for (int j = 0; j < kColsPerLane; ++j) {
                int col = kStart + lane_half * kColsPerLane + j;
                if (col > row_global) s_local[j] = -INFINITY;
            }
        }

        // Mask out-of-bounds columns.
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) {
            int col = kStart + lane_half * kColsPerLane + j;
            if (col >= S) s_local[j] = -INFINITY;
        }

        // ---- Online softmax update.
        // Row-max across this lane's columns then across the lane-pair.
        float m_new = m_i;
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) m_new = fmaxf(m_new, s_local[j]);
        m_new = fmaxf(m_new, __shfl_xor_sync(kFullMask, m_new, 1));

        float p_local[kColsPerLane];
        float l_chunk = 0.0f;
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) {
            p_local[j] = (s_local[j] == -INFINITY) ? 0.0f : __expf(s_local[j] - m_new);
            l_chunk += p_local[j];
        }
        l_chunk += __shfl_xor_sync(kFullMask, l_chunk, 1);

        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
        // Rescale the running output.
        #pragma unroll
        for (int d = 0; d < kDPerLane; ++d) o_i[d] *= alpha;

        // Accumulate new contribution: O_i += sum_j p_local[j] * V[col=j, d].
        // Each lane contributes to the FULL D dimension of its row, but only
        // owns kDPerLane elements of D. Since both lane-halves cooperate on
        // the same row, lane 0 handles d in [0, D/2) and lane 1 handles
        // d in [D/2, D). p_local is the per-lane block of columns; v needs
        // to be read from smemV at (col_global, d_owned_by_this_lane).
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) {
            int col = lane_half * kColsPerLane + j;
            if (kStart + col >= S) continue;
            #pragma unroll
            for (int d = 0; d < kDPerLane; ++d) {
                float vv = __half2float(
                    smemV_at(stage)[col * D + lane_half * kDPerLane + d]);
                o_i[d] += p_local[j] * vv;
            }
        }
        // exchange the partial O contributions between the two lanes
        // of the row-pair: each lane handled its own column-block, but
        // need each lane to hold the contribution to the D-elements it owns
        // from BOTH column-blocks. Since both lanes accumulated into o_i
        // for their own d-range using p_local from their own j-range, the
        // result is already partitioned: lane 0 has O[0:D/2] from cols 0..31,
        // lane 1 has O[D/2:D] from cols 32..63. need each lane to also
        // have the other lane's column contribution to its d-range.
        //
        // To do this: exchange p across the lane-pair and re-do the V
        // accumulation. This second pass is the price for the simple layout.
        float p_other[kColsPerLane];
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) {
            p_other[j] = __shfl_xor_sync(kFullMask, p_local[j], 1);
        }
        #pragma unroll
        for (int j = 0; j < kColsPerLane; ++j) {
            int col_partner = (1 - lane_half) * kColsPerLane + j;
            if (kStart + col_partner >= S) continue;
            #pragma unroll
            for (int d = 0; d < kDPerLane; ++d) {
                float vv = __half2float(
                    smemV_at(stage)[col_partner * D + lane_half * kDPerLane + d]);
                o_i[d] += p_other[j] * vv;
            }
        }

        l_i = alpha * l_i + l_chunk;
        m_i = m_new;

        stage = next;
    }

    // ---- Normalise and write back.
    float inv_l = (l_i == 0.0f) ? 0.0f : 1.0f / l_i;
    if (row_valid) {
        #pragma unroll
        for (int d = 0; d < kDPerLane; ++d) {
            int dg = lane_half * kDPerLane + d;
            Oh[row_global * D + dg] = __float2half(o_i[d] * inv_l);
        }
        // One lane per row writes lse.
        if (lane_half == 0) {
            Lh[row_global] = (l_i == 0.0f) ? -INFINITY : (m_i + logf(l_i));
        }
    }
}

}  // namespace

void launch_flash_attention_fwd(
    const __half* Q, const __half* K, const __half* V,
    __half* O, float* lse,
    int B, int H, int S, int D,
    float softmax_scale, bool causal,
    cudaStream_t stream)
{
    dim3 block(kThreads);
    dim3 grid((S + BLOCK_M - 1) / BLOCK_M, B * H);

    // Shared memory: Q tile (BLOCK_M*D fp16) + 2 KV stages (each 2*BLOCK_N*D fp16).
    auto run = [&](auto D_constant) {
        constexpr int Dc = decltype(D_constant)::value;
        size_t smem_bytes = (BLOCK_M * Dc + 2 * 2 * BLOCK_N * Dc) * sizeof(__half);
        // Allow >48KB shared.
        cudaFuncSetAttribute(
            flash_attention_fwd_kernel<Dc>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        flash_attention_fwd_kernel<Dc>
            <<<grid, block, smem_bytes, stream>>>(
                Q, K, V, O, lse, B, H, S, softmax_scale, causal);
    };

    if (D == 64)        run(std::integral_constant<int, 64>{});
    else if (D == 128)  run(std::integral_constant<int, 128>{});
    else if (D == 32)   run(std::integral_constant<int, 32>{});
    else {
        std::fprintf(stderr, "[flash_attention_fwd] unsupported D=%d (allowed: 32, 64, 128)\n", D);
        std::abort();
    }
    GKS_CHECK_LAUNCH();
}

}  // namespace gks
