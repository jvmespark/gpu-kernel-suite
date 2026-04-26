// csrc/include/cp_async.cuh
//
// wrappers around the Ampere 'cp.async' instructions and pipeline barriers.
// used inline-PTX form rather than <cuda_pipeline.h> for explicit control
// over cache-streaming hint ('cp.async.cg.shared.global' for 16-byte loads is bypass-L1)
//
// Usage pattern, double-buffered:
//
//   stage = 0;
//   load_tile_async(smem[stage], gmem_ptr_for_k=0);   // commit group 0
//   cp_async_commit();
//
//   for (int k = 0; k < K; k += BK) {
//     int next = stage ^ 1;
//     if (k + BK < K) {
//       load_tile_async(smem[next], gmem_ptr_for_k=k+BK);
//       cp_async_commit();
//     }
//     cp_async_wait<1>();   // wait until at most 1 group in flight
//     __syncthreads();
//     compute_tile(smem[stage]);
//     stage = next;
//   }

#pragma once

#include "common.cuh"

namespace gks {

// `cp.async.cg.shared.global` — 16-byte cache-bypass copy.
GKS_DEVICE void cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
#if (__CUDA_ARCH__ >= 800)
    unsigned smem_int_ptr = __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_int_ptr), "l"(gmem_ptr));
#else
    // Fallback: do a regular store.
    *reinterpret_cast<float4*>(smem_ptr) = *reinterpret_cast<const float4*>(gmem_ptr);
#endif
}

// `cp.async.ca.shared.global` — 4-byte cache-all variant.
GKS_DEVICE void cp_async_4B(void* smem_ptr, const void* gmem_ptr) {
#if (__CUDA_ARCH__ >= 800)
    unsigned smem_int_ptr = __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_int_ptr), "l"(gmem_ptr));
#else
    *reinterpret_cast<float*>(smem_ptr) = *reinterpret_cast<const float*>(gmem_ptr);
#endif
}

// Commit all `cp.async` instructions made since the last commit into a new
// group. Any `cp.async.wait_group N` calls made now will wait until at most
// N groups are still in flight.
GKS_DEVICE void cp_async_commit() {
#if (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
GKS_DEVICE void cp_async_wait() {
#if (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

GKS_DEVICE void cp_async_wait_all() {
#if (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

}  // namespace gks
