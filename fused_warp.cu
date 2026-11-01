// fused_warp.cu: see fused_warp.h. One thread per output pixel, all 3 channels.
#include "fused_warp.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

// 4 neighbours + weights for bilinear sampling at (x, y); x, y must already be clamped to the plane
struct Taps {
    int i00, i01, i10, i11;
    float ax, ay;

    __device__ Taps(float x, float y, int w, int h) {
        const int x0 = (int)x, y0 = (int)y;  // x, y >= 0, so truncation == floor
        const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
        ax = x - x0;
        ay = y - y0;
        i00 = y0 * w + x0; i01 = y0 * w + x1;
        i10 = y1 * w + x0; i11 = y1 * w + x1;
    }

    __device__ float operator()(const float* __restrict__ p) const {
        const float top = p[i00] * (1.f - ax) + p[i01] * ax;
        const float bot = p[i10] * (1.f - ax) + p[i11] * ax;
        return top * (1.f - ay) + bot * ay;
    }
};

__global__ void fused_warp_kernel(const float* __restrict__ img0, const float* __restrict__ img1,
                                  const float* __restrict__ flow, const float* __restrict__ mask,
                                  float* __restrict__ out, int H, int W, int h, int w) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    // 1) upsample flow + mask like F.interpolate(bilinear, align_corners=False):
    //    half-pixel centres, source coordinate clamped below at 0
    const float sx = fmaxf((x + 0.5f) * ((float)w / W) - 0.5f, 0.f);
    const float sy = fmaxf((y + 0.5f) * ((float)h / H) - 0.5f, 0.f);
    const Taps lo(sx, sy, w, h);
    const int lo_plane = h * w;
    const float kx = (float)W / w, ky = (float)H / h;  // low-res pixels -> full-res pixels
    const float f0x = lo(flow) * kx, f0y = lo(flow + lo_plane) * ky;
    const float f1x = lo(flow + 2 * lo_plane) * kx, f1y = lo(flow + 3 * lo_plane) * ky;
    const float m = 1.f / (1.f + expf(-lo(mask)));

    // 2) backward-warp both frames like grid_sample(bilinear, border, align_corners=True):
    //    sample at exactly (x + fx, y + fy), clamped into the image (no half-pixel offset here)
    const Taps t0(fminf(fmaxf(x + f0x, 0.f), W - 1.f), fminf(fmaxf(y + f0y, 0.f), H - 1.f), W, H);
    const Taps t1(fminf(fmaxf(x + f1x, 0.f), W - 1.f), fminf(fmaxf(y + f1y, 0.f), H - 1.f), W, H);

    // 3) blend
    const int plane = H * W, o = y * W + x;
    for (int c = 0; c < 3; ++c)
        out[c * plane + o] = m * t0(img0 + c * plane) + (1.f - m) * t1(img1 + c * plane);
}

}  // namespace

void fused_warp(const float* img0, const float* img1, const float* flow, const float* mask,
                float* out, int H, int W, int h, int w) {
    const dim3 block(32, 8), grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
    fused_warp_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(img0, img1, flow, mask, out, H, W, h, w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
