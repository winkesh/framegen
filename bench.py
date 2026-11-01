# bench.py: python bench.py data/vimeo_triplet   -- ms per generated frame + precision quality check
import sys, torch
from contextlib import nullcontext
from torch.utils.data import DataLoader
from train import Net, Triplets

PREC = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}

def ctx(p):
    return nullcontext() if PREC[p] is None else torch.autocast("cuda", PREC[p])

net = Net().cuda().eval()
net.load_state_dict(torch.load("ckpt/best.pt", map_location="cuda"))
print(torch.cuda.get_device_name(0))

# speed: H, W must be multiples of 16, so 1080p is padded to 1088
for name, H, W in (("720p", 720, 1280), ("1080p", 1088, 1920), ("1440p", 1440, 2560)):
    i0, i1 = torch.rand(1, 3, H, W, device="cuda"), torch.rand(1, 3, H, W, device="cuda")
    row = []
    for p in PREC:
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), ctx(p):
            for _ in range(10):
                net(i0, i1)
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(50):
                net(i0, i1)
            e.record()
            torch.cuda.synchronize()
        row.append(f"{p} {s.elapsed_time(e) / 50:6.2f} ms ({torch.cuda.max_memory_allocated() / 2**20:.0f} MiB)")
    print(f"{name:6s} " + "   ".join(row))

# quality: does lower precision cost PSNR?
test = DataLoader(Triplets(sys.argv[1], "tri_testlist.txt", False), 16, num_workers=4)
for p in PREC:
    scores = []
    with torch.no_grad(), ctx(p):
        for i0, gt, i1 in test:
            i0, gt, i1 = i0.cuda(), gt.cuda(), i1.cuda()
            pred = (net(i0, i1)[-1].float().clamp(0, 1) * 255).round() / 255
            scores.append(-10 * torch.log10(((pred - gt) ** 2).mean((1, 2, 3))))
    print(f"{p} test PSNR {torch.cat(scores).mean().item():.2f} dB")
