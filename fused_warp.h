#pragma once
// Fused tail of Net.forward(..., scale<1): one pass instead of ~20 full-res PyTorch ops.
//   flow_up = bilinear_upsample(flow) * s,  mask_up = bilinear_upsample(mask)   (align_corners=False)
//   m = sigmoid(mask_up)
//   out = m * warp(img0, flow_up[0:2]) + (1 - m) * warp(img1, flow_up[2:4])   (border padding, align_corners=True)
// img0/img1/out: 3xHxW, flow: 4xhxw, mask: 1xhxw; float32, contiguous, on the GPU; H = s*h, W = s*w.
// stream: a cudaStream_t (nullptr = default stream). Returns the launch's cudaError_t (0 = ok).
int fused_warp(const float* img0, const float* img1, const float* flow, const float* mask,
               float* out, int H, int W, int h, int w, void* stream);
