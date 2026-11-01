# valorant_eval.py: python valorant_eval.py data/valorant  -- 1080p game test: quality + speed per flow scale
import glob, sys, cv2, numpy as np, torch, torch.nn.functional as F
from train import Net

EVERY = 20  # test every 20th clean triplet (~900 of 18.5k)
SCALES = (1.0, 0.5, 0.25)

net = Net().cuda().eval()
net.load_state_dict(torch.load("ckpt/best.pt", map_location="cuda"))
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def dis_interp(a, b):  # Stage 1 method, same as flow_vimeo.py
    def warp(img, flow):
        h, w = flow.shape[:2]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    f01, f10 = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    return cv2.addWeighted(warp(a, -0.25 * f01 + 0.25 * f10), 0.5, warp(b, 0.25 * f01 - 0.25 * f10), 0.5, 0)


def net_interp(a, b, scale):
    # pad 1080 -> 1088 so every scale stays a multiple of 16
    x0, x1 = (F.pad(torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, 8), mode="replicate")
              for f in (a, b))
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        p = net(x0, x1, scale)[-1][..., :1080, :]
    return (p.float().clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()


scores = {k: [] for k in ("blend", "DIS", *(f"net@{s}" for s in SCALES))}
n = 0
for path in sorted(glob.glob(sys.argv[1] + "/*.mp4")):
    cap, win = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        win.append(f)
        if len(win) < 3:
            continue
        a, gt, b = win
        win = win[2:]
        if np.array_equal(a, gt) or np.array_equal(gt, b):
            continue
        n += 1
        if n % EVERY:
            continue
        scores["blend"].append(cv2.PSNR(cv2.addWeighted(a, 0.5, b, 0.5, 0), gt))
        scores["DIS"].append(cv2.PSNR(dis_interp(a, b), gt))
        for s in SCALES:
            scores[f"net@{s}"].append(cv2.PSNR(net_interp(a, b, s), gt))

print(f"{len(scores['blend'])} Valorant triplets, 1080p, outer frames 1/30 s apart")
for k, v in scores.items():
    print(f"  {k:9s} {np.mean(v):.2f} dB")

x0, x1 = torch.rand(1, 3, 1088, 1920, device="cuda"), torch.rand(1, 3, 1088, 1920, device="cuda")
print(f"speed on {torch.cuda.get_device_name(0)}, 1080p fp16:")
for s in SCALES:
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for _ in range(10):
            net(x0, x1, s)
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(50):
            net(x0, x1, s)
        t1.record()
        torch.cuda.synchronize()
    print(f"  net@{s:<5} {t0.elapsed_time(t1) / 50:.2f} ms")
