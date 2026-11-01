# bench_pipeline.py: whole 1080p frame (flow at 1/4) on this GPU: PyTorch tail vs fused CUDA tail, eager vs compiled
#   PATH=~/.venvs/framegen/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6 ~/.venvs/framegen/bin/python bench_pipeline.py
import torch
from torch.utils.cpp_extension import load
import train
from check_warp import ms

ext = load("fused_warp", ["fused_warp_ext.cpp", "fused_warp.cu"], extra_cuda_cflags=["-O3", "-ccbin", "/usr/bin/g++-13"])
net = train.Net().cuda().eval()
net.load_state_dict(torch.load("ckpt_hr/best.pt", map_location="cuda"))
x0, x1 = torch.rand(1, 3, 1088, 1920, device="cuda"), torch.rand(1, 3, 1088, 1920, device="cuda")


def run(model):
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        return model(x0, x1, 0.25)[-1]


train.FUSED = None
ref = run(net)
print(f"eager, pytorch tail    {ms(lambda: run(net)):6.2f} ms")
train.FUSED = ext
err = (run(net) - ref).abs().max().item()
print(f"eager, fused tail      {ms(lambda: run(net)):6.2f} ms   (max diff vs pytorch tail {err:.1e})")
compiled = torch.compile(net, mode="max-autotune-no-cudagraphs")
print(f"compiled, fused tail   {ms(lambda: run(compiled)):6.2f} ms")


def graphed(model):
    # record the whole frame once (x0/x1 are the fixed input buffers), then replay it with one launch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run(model)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run(model)
    return g, out


for name, model in (("eager", net), ("compiled", compiled)):
    g, out = graphed(model)
    g.replay()
    err = (out - ref).abs().max().item()
    print(f"{name}+CUDA graph, fused  {ms(g.replay):6.2f} ms   (max diff {err:.1e})")
