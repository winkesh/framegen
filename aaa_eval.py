# aaa_eval.py: AAA gameplay test (Medal clips picked by aaa_scan.log), blend vs DIS vs our net, per game.
#   python aaa_eval.py aaa_scan.log ckpt_hr/best.pt
# clip kept if <=3 cuts/min and <35% duplicate frames (sub-60 games are fine: we only use triplets of 3 distinct frames)
# triplet skipped if it holds a duplicate or a cut: diffs must be >0.3 and within 4x(+5) of each other
import re, sys
from collections import defaultdict
import cv2, numpy as np, torch
import torch.nn.functional as F
from train import Net

EVERY = 10
MAX_CUTS_PER_MIN = float(sys.argv[3]) if len(sys.argv) > 3 else 3  # pass 1e9 for long single-take recordings (detector misfires on fast turns)
if sys.argv[2].endswith("flownet.pkl"):  # pretrained RIFE 4.25 (rife.py port)
    from rife import Rife
    net = Rife.load(sys.argv[2]).cuda().eval()
    SCALES = (1.0, 0.5, 0.25)  # 1.0 = RIFE as trained; <1 = our pipeline (flow on shrunk frames, full-res warp)
else:
    net = Net().cuda().eval()
    net.load_state_dict(torch.load(sys.argv[2], map_location="cuda"))
    SCALES = (0.25, 0.5)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def dis_interp(a, b):  # Stage 1 method, copied from valorant_eval.py
    def warp(img, flow):
        h, w = flow.shape[:2]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    f01, f10 = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    return cv2.addWeighted(warp(a, -0.25 * f01 + 0.25 * f10), 0.5, warp(b, 0.25 * f01 - 0.25 * f10), 0.5, 0)


def net_interp(a, b, scale):  # pad height to a multiple of 64 so every scale stays a multiple of 16, crop back after
    H = a.shape[0]
    x0, x1 = (F.pad(torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, -H % 64), mode="replicate")
              for f in (a, b))
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        p = net(x0, x1, scale)[-1][..., :H, :]
    return (p.float().clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()

clips = []
for line in open(sys.argv[1]):
    m = re.search(r"(\S+\.(?:mp4|webm|mkv))\s+\d+x(\d+)\s+([\d.]+)fps\s+([\d.]+)s cuts=\s*(\d+) dup=([\d.]+)", line)
    path, h, fps, dur, cuts, dup = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)), float(m.group(6))
    if h >= 900 and fps > 55 and cuts <= MAX_CUTS_PER_MIN * dur / 60 and dup < 0.35:
        clips.append(path)

small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
scores = defaultdict(lambda: defaultdict(list))
for path in clips:
    game = path.split("/")[-2]
    cap, win, n = cv2.VideoCapture(path), [], 0
    every = max(EVERY, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 300)  # <=~300 samples per clip, spread over all of it
    while True:
        ok, f = cap.read()
        if not ok:
            break
        win.append(f if f.shape[0] <= 1080 else cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA))  # 1440p/4K (16:9) -> 1080p
        if len(win) < 3:
            continue
        a, gt, b = win
        win = win[1:]  # sliding; triplets overlap but we subsample anyway
        s = [small(x) for x in (a, gt, b)]
        d0, d1 = np.abs(s[1] - s[0]).mean(), np.abs(s[2] - s[1]).mean()
        if min(d0, d1) < 0.3 or max(d0, d1) > 4 * min(d0, d1) + 5:
            continue
        n += 1
        if n % every:
            continue
        r = scores[game]
        r["blend"].append(cv2.PSNR(cv2.addWeighted(a, 0.5, b, 0.5, 0), gt))
        r["DIS"].append(cv2.PSNR(dis_interp(a, b), gt))
        for sc in SCALES:
            r[f"net@{sc}"].append(cv2.PSNR(net_interp(a, b, sc), gt))
    print(f"  {path}: {n} clean triplets", flush=True)

print(f"\n{len(clips)} clips, ckpt {sys.argv[2]}, outer frames 2 game frames apart")
for game, r in sorted(scores.items()):
    print(f"{game:35s} n={len(r['blend']):4d}  " + "  ".join(f"{k} {np.mean(v):.2f}" for k, v in r.items()))
