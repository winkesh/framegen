# bench_local.py: ms per generated frame on this GPU, fine-tuned width-1 model (ckpt_hr/best.pt)
import torch
from train import Net

net = Net().cuda().eval()
net.load_state_dict(torch.load("ckpt_hr/best.pt", map_location="cuda"))
print(torch.cuda.get_device_name(0))
for name, H, W in (("720p", 720, 1280), ("1080p", 1088, 1920)):
    i0, i1 = torch.rand(1, 3, H, W, device="cuda"), torch.rand(1, 3, H, W, device="cuda")
    for scale in (1.0, 0.5, 0.25):
        if H * scale % 16:
            continue
        row = []
        for prec, dt in (("fp32", None), ("fp16", torch.float16)):
            ctx = torch.autocast("cuda", dt) if dt else torch.autocast("cuda", enabled=False)
            with torch.no_grad(), ctx:
                for _ in range(20):
                    net(i0, i1, scale)
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(100):
                    net(i0, i1, scale)
                e.record()
                torch.cuda.synchronize()
            row.append(f"{prec} {s.elapsed_time(e) / 100:6.2f} ms")
        print(f"{name:6s} flow@{scale:<5} " + "   ".join(row))
