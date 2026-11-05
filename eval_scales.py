# eval_scales.py: score one checkpoint (any --width) at several flow scales on the held-out Medal AAA clips, with
# aaa_eval.py's exact rules (clip filter, clean triplets, ~300 samples per clip, fp16 autocast), so the 1/4 column
# reproduces aaa_eval's net@0.25 numbers. Used to compare smaller / lower-res models against ckpt_game.
#   python eval_scales.py <ckpt> [--width 1.0] [--scales 0.25 0.125] [--scan aaa_scan_paths.log]
import argparse, re
from collections import defaultdict
import cv2, numpy as np, torch
import torch.nn.functional as F
from train import Net

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--width", type=float, default=1.0)
p.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.125])
p.add_argument("--scan", default="aaa_scan_paths.log")
a = p.parse_args()

net = Net(a.width).cuda().eval()
net.load_state_dict(torch.load(a.ckpt, map_location="cuda"))


def net_interp(x, y, scale):  # pad so the flow input (H * scale) stays a multiple of 16, crop back after
    H = x.shape[0]
    pad = -H % int(16 / scale)
    i0, i1 = (F.pad(torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, pad), mode="replicate")
              for f in (x, y))
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        out = net(i0, i1, scale)[-1][..., :H, :]
    return (out.float().clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()


clips = []
for line in open(a.scan):  # aaa_eval.py's clip filter (default 3 cuts/min)
    m = re.search(r"(\S+\.(?:mp4|webm|mkv))\s+\d+x(\d+)\s+([\d.]+)fps\s+([\d.]+)s cuts=\s*(\d+) dup=([\d.]+)", line)
    path, h, fps, dur, cuts, dup = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)), float(m.group(6))
    if h >= 900 and fps > 55 and cuts <= 3 * dur / 60 and dup < 0.35:
        clips.append(path)

small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
scores = defaultdict(lambda: defaultdict(list))
for path in clips:
    game = path.split("/")[-2]
    cap, win, n = cv2.VideoCapture(path), [], 0
    every = max(10, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 300)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        win.append(f if f.shape[0] <= 1080 else cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA))
        if len(win) < 3:
            continue
        x, gt, y = win
        win = win[1:]
        s = [small(v) for v in (x, gt, y)]
        d0, d1 = np.abs(s[1] - s[0]).mean(), np.abs(s[2] - s[1]).mean()
        if min(d0, d1) < 0.3 or max(d0, d1) > 4 * min(d0, d1) + 5:
            continue
        n += 1
        if n % every:
            continue
        scores[game]["blend"].append(cv2.PSNR(cv2.addWeighted(x, 0.5, y, 0.5, 0), gt))
        for sc in a.scales:
            scores[game][f"net@{sc}"].append(cv2.PSNR(net_interp(x, y, sc), gt))

params = sum(t.numel() for t in net.parameters()) / 1e6
print(f"{a.ckpt}  width {a.width}  {params:.2f}M params  ({len(clips)} clips)")
for game, r in sorted(scores.items()):
    print(f"  {game:35s} n={len(r['blend']):4d}  " + "  ".join(f"{k} {np.mean(v):.2f}" for k, v in r.items()), flush=True)
