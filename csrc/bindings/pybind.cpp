// csrc/bindings/pybind.cpp

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include "launch.h"

namespace {

void check_cuda_fp32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(),       name, " must be on CUDA");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dtype() == torch::kFloat32, name, " must be float32");
}

void check_cuda_fp16(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(),       name, " must be on CUDA");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dtype() == torch::kFloat16, name, " must be float16");
}

torch::Tensor sgemm_tiled(torch::Tensor A, torch::Tensor B) {
    check_cuda_fp32(A, "A");
    check_cuda_fp32(B, "B");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A, B must be 2D");
    int M = A.size(0), K = A.size(1);
    int K2 = B.size(0), N = B.size(1);
    TORCH_CHECK(K == K2, "shape mismatch: A is ", M, "x", K, ", B is ", K2, "x", N);
    auto C = torch::empty({M, N}, A.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_sgemm_tiled(A.data_ptr<float>(), B.data_ptr<float>(),
                            C.data_ptr<float>(), M, N, K, stream);
    return C;
}

torch::Tensor sgemm_wmma(torch::Tensor A, torch::Tensor B) {
    check_cuda_fp16(A, "A");
    check_cuda_fp16(B, "B");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A, B must be 2D");
    int M = A.size(0), K = A.size(1);
    int K2 = B.size(0), N = B.size(1);
    TORCH_CHECK(K == K2, "shape mismatch: A is ", M, "x", K, ", B is ", K2, "x", N);
    auto C = torch::empty({M, N}, A.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_sgemm_wmma(
        reinterpret_cast<const __half*>(A.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(B.data_ptr<at::Half>()),
        C.data_ptr<float>(), M, N, K, stream);
    return C;
}

torch::Tensor softmax(torch::Tensor x) {
    check_cuda_fp32(x, "x");
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    auto orig = x.sizes().vec();
    int cols = x.size(-1);
    int rows = x.numel() / cols;
    auto x2 = x.reshape({rows, cols});
    auto y = torch::empty_like(x2);
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_softmax(x2.data_ptr<float>(), y.data_ptr<float>(), rows, cols, stream);
    return y.reshape(orig);
}

torch::Tensor rmsnorm(torch::Tensor x, c10::optional<torch::Tensor> gain, double eps) {
    check_cuda_fp32(x, "x");
    int cols = x.size(-1);
    int rows = x.numel() / cols;
    auto x2 = x.reshape({rows, cols});
    const float* gain_ptr = nullptr;
    torch::Tensor gain_t;
    if (gain.has_value()) {
        gain_t = gain.value();
        check_cuda_fp32(gain_t, "gain");
        TORCH_CHECK(gain_t.numel() == cols, "gain must have ", cols, " elements");
        gain_ptr = gain_t.data_ptr<float>();
    }
    auto y = torch::empty_like(x2);
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_rmsnorm(x2.data_ptr<float>(), gain_ptr, y.data_ptr<float>(),
                        rows, cols, (float)eps, stream);
    return y.reshape(x.sizes());
}

torch::Tensor fused_softmax_rmsnorm(torch::Tensor x, c10::optional<torch::Tensor> gain, double eps) {
    check_cuda_fp32(x, "x");
    int cols = x.size(-1);
    int rows = x.numel() / cols;
    auto x2 = x.reshape({rows, cols});
    const float* gain_ptr = nullptr;
    torch::Tensor gain_t;
    if (gain.has_value()) {
        gain_t = gain.value();
        check_cuda_fp32(gain_t, "gain");
        TORCH_CHECK(gain_t.numel() == cols, "gain must have ", cols, " elements");
        gain_ptr = gain_t.data_ptr<float>();
    }
    auto y = torch::empty_like(x2);
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_fused_softmax_rmsnorm(x2.data_ptr<float>(), gain_ptr, y.data_ptr<float>(),
                                      rows, cols, (float)eps, stream);
    return y.reshape(x.sizes());
}

std::vector<torch::Tensor> flash_attention_fwd(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    double softmax_scale, bool causal)
{
    check_cuda_fp16(Q, "Q");
    check_cuda_fp16(K, "K");
    check_cuda_fp16(V, "V");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4,
                "Q, K, V must be 4D [B, H, S, D]");
    int B = Q.size(0), H = Q.size(1), S = Q.size(2), D = Q.size(3);
    TORCH_CHECK(K.sizes() == Q.sizes() && V.sizes() == Q.sizes(),
                "K, V must match Q shape");
    auto O = torch::empty_like(Q);
    auto lse = torch::empty({B, H, S}, Q.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_flash_attention_fwd(
        reinterpret_cast<const __half*>(Q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(K.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(V.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(O.data_ptr<at::Half>()),
        lse.data_ptr<float>(),
        B, H, S, D, (float)softmax_scale, causal, stream);
    return {O, lse};
}

std::vector<torch::Tensor> quantize_per_row(torch::Tensor x) {
    check_cuda_fp32(x, "x");
    int cols = x.size(-1);
    int rows = x.numel() / cols;
    auto x2 = x.reshape({rows, cols});
    auto y = torch::empty({rows, cols}, x.options().dtype(torch::kInt8));
    auto scale = torch::empty({rows}, x.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_quantize_per_row(x2.data_ptr<float>(),
                                  y.data_ptr<int8_t>(),
                                  scale.data_ptr<float>(),
                                  rows, cols, stream);
    auto y_shape = x.sizes().vec();
    return {y.reshape(y_shape), scale};
}

torch::Tensor dequantize_per_row(torch::Tensor x, torch::Tensor scale) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kInt8, "x must be int8 cuda contiguous");
    TORCH_CHECK(scale.is_cuda() && scale.dtype() == torch::kFloat32, "scale must be float32 cuda");
    int cols = x.size(-1);
    int rows = x.numel() / cols;
    auto x2 = x.reshape({rows, cols});
    auto y = torch::empty({rows, cols}, x.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    gks::launch_dequantize_per_row(x2.data_ptr<int8_t>(),
                                    scale.data_ptr<float>(),
                                    y.data_ptr<float>(),
                                    rows, cols, stream);
    return y.reshape(x.sizes());
}

}

PYBIND11_MODULE(_gks_cuda, m) {
    m.doc() = "GPU Kernel Suite CUDA backend";
    m.def("sgemm_tiled",            &sgemm_tiled,            "Tiled SGEMM (FP32)");
    m.def("sgemm_wmma",             &sgemm_wmma,             "WMMA SGEMM (FP16 -> FP32)");
    m.def("softmax",                &softmax,                "Online softmax along last axis");
    m.def("rmsnorm",                &rmsnorm,                "RMSNorm",
          py::arg("x"), py::arg("gain") = py::none(), py::arg("eps") = 1e-6);
    m.def("fused_softmax_rmsnorm",  &fused_softmax_rmsnorm,  "Fused softmax(rmsnorm(x))",
          py::arg("x"), py::arg("gain") = py::none(), py::arg("eps") = 1e-6);
    m.def("flash_attention_fwd",    &flash_attention_fwd,    "FlashAttention v1 forward",
          py::arg("Q"), py::arg("K"), py::arg("V"),
          py::arg("softmax_scale"), py::arg("causal"));
    m.def("quantize_per_row",       &quantize_per_row,       "Per-row symmetric INT8 quantize");
    m.def("dequantize_per_row",     &dequantize_per_row,     "Per-row INT8 dequantize");
}
