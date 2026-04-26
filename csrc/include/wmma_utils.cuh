// csrc/include/wmma_utils.cuh
//
// wrappers around `nvcuda::wmma`.
// use the 16×16×16 fp16-input, fp32-accum shape to match Ampere's `mma.sync.aligned`
// instruction (`m16n16k16.row.col.f32.f16.f16.f32`) and to align with
// our 128×128 SGEMM tile (eight 16*16 row-tiles * eight 16*16 col-tiles).

#pragma once

#include "common.cuh"
#include <mma.h>

namespace gks {
namespace wmma_utils {

using namespace nvcuda;

constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;

using FragA = wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major>;
using FragB = wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, __half, wmma::col_major>;
using FragC = wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float>;

GKS_DEVICE void fill_zero(FragC& c) {
    wmma::fill_fragment(c, 0.0f);
}

GKS_DEVICE void mma(FragC& c, const FragA& a, const FragB& b) {
    wmma::mma_sync(c, a, b, c);
}

}  // namespace wmma_utils
}  // namespace gks
