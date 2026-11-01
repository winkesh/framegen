# check_warp.py: fused CUDA tail vs the PyTorch version, correctness + timing
#   TORCH_CUDA_ARCH_LIST=8.6 ~/.venvs/framegen/bin/python check_warp.py
import torch
from torch.utils.cpp_extension import load
from train import resize, warp

ext = load("fused_warp", ["fused_warp_ext.cpp", "fused_warp.cu"],
           extra_cuda_cflags=["-O3", "-ccbin", "/usr/bin/g++-13"], verbose=False)


def reference(i0, i1, flow, mask, s=4):
    flow, mask = resize(flow, s) * s, resize(mask, s)
    m = torch.sigmoid(mask)
    return m * warp(i0, flow[:, :2]) + (1 - m) * warp(i1, flow[:, 2:])


def ms(fn):
    for _ in range(20):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(100):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 100


torch.manual_seed(0)
H, W = 1088, 1920
i0, i1 = torch.rand(2, 1, 3, H, W, device="cuda").unbind(0)
flow = torch.randn(1, 4, H // 4, W // 4, device="cuda") * 5  # up to ~+-60 px full-res: exercises the border clamp
mask = torch.randn(1, 1, H // 4, W // 4, device="cuda") * 3
ref, out = reference(i0, i1, flow, mask), ext.fused_warp(i0, i1, flow, mask)
err = (out - ref).abs()
print(f"max abs error {err.max().item():.2e}   mean {err.mean().item():.2e}")
# the reference round-trips coordinates through grid_sample's [-1, 1] normalisation (~1e-4 px of fp32 error),
# so on pure-noise images ~1e-4 is expected; a half-pixel or clamp bug shows up as ~0.1 or more
assert err.max().item() < 1e-3, "mismatch: check the half-pixel offsets and the clamps"

print(f"pytorch {ms(lambda: reference(i0, i1, flow, mask)):.2f} ms   "
      f"fused {ms(lambda: ext.fused_warp(i0, i1, flow, mask)):.2f} ms   (1080p, {torch.cuda.get_device_name(0)})")
