// fused_warp_ext.cpp: PyTorch binding for fused_warp. Plain C++ only; all CUDA lives in fused_warp.cu.
#include <torch/extension.h>
#include "fused_warp.h"

static void check(const torch::Tensor& t, int64_t channels, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on the GPU");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dim() == 4 && t.size(0) == 1 && t.size(1) == channels, name, " must be 1x", channels, "xHxW");
}

// stream: torch.cuda.current_stream().cuda_stream; the default 0 is PyTorch's default (legacy) stream
static torch::Tensor fused_warp_py(torch::Tensor img0, torch::Tensor img1, torch::Tensor flow, torch::Tensor mask,
                                   int64_t stream) {
    check(img0, 3, "img0");
    check(img1, 3, "img1");
    check(flow, 4, "flow");
    check(mask, 1, "mask");
    TORCH_CHECK(img1.sizes() == img0.sizes(), "img0 and img1 must have the same shape");
    TORCH_CHECK(mask.size(2) == flow.size(2) && mask.size(3) == flow.size(3), "mask must match flow's HxW");
    TORCH_CHECK(img1.device() == img0.device() && flow.device() == img0.device() && mask.device() == img0.device(),
                "all inputs must be on the same GPU");
    const int H = img0.size(2), W = img0.size(3), h = flow.size(2), w = flow.size(3);
    TORCH_CHECK(H % h == 0 && W % w == 0 && H / h == W / w, "image size must be the flow size times one integer factor");

    const at::OptionalDeviceGuard guard(img0.device());
    auto out = torch::empty_like(img0);
    const int err = fused_warp(img0.data_ptr<float>(), img1.data_ptr<float>(), flow.data_ptr<float>(),
                               mask.data_ptr<float>(), out.data_ptr<float>(), H, W, h, w, (void*)stream);
    TORCH_CHECK(err == 0, "fused_warp launch failed: cudaError ", err);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_warp", &fused_warp_py, "upsample flow/mask + warp both frames + blend, in one pass",
          pybind11::arg("img0"), pybind11::arg("img1"), pybind11::arg("flow"), pybind11::arg("mask"),
          pybind11::arg("stream") = 0);
}
