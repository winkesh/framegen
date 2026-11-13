# cut_tune.py: find a scene cut rule (app/cut.h) with more hits at zero false alarms. For every consecutive pair it
# computes the thumbnail rule's features on the app's own thumbnails (4x4 average of the 1/4-res frame): motion d (mean
# abs difference x255), the median of the previous 30 d, hue/saturation histogram correlation; and the network's warp
# disagreement e: both 1/4-res frames warped to the middle by the net's flows, mean abs difference x255 (low when the
# flow explains the motion, high when there is no motion to explain, i.e. a cut), with the median of the previous 30 e.
# Three streams:
#   clips          every pair of the plain clips: no cuts, so any fire is a false alarm
#   other games    the clips spliced into each other every 60 frames: a cut at every splice
#   same game      each clip spliced with itself 4 s ahead every 45 frames: cuts between shots that look alike, like
#                  cutscene cuts
#   python cut_tune.py [ckpt=ckpt_game_w0.75_leaky_d4/best.pt]
import glob, itertools, sys
from collections import deque
import cv2, numpy as np, torch
import torch.nn.functional as F
import train
from train import resize, warp

H = 1088
CLIPS = sorted(glob.glob("clips/*.mp4"))
net = train.load_net(sys.argv[1] if len(sys.argv) > 1 else "ckpt_game_w0.75_leaky_d4/best.pt").eval()


def quarter(f):  # the net's input: 1/4 of the padded frame
    t = torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255
    return resize(F.pad(t, (0, 0, 0, H - t.shape[2]), mode="replicate"), 0.25)


def hist(t):
    u8 = (np.clip(t, 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0).copy()
    return cv2.calcHist([cv2.cvtColor(u8, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])


def frames(path, start=0, count=10**9):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(count):
        ok, f = cap.read()
        if not ok:
            return
        yield f


def plain():
    for c in CLIPS:
        first = True
        for f in frames(c):
            yield f, False, first  # (frame, is a cut from the previous frame, starts a new stream)
            first = False


def other():
    caps = [frames(c) for c in CLIPS]
    for k in itertools.count():
        for i, g in enumerate(caps):
            for j in range(60):
                f = next(g, None)
                if f is None:
                    return
                yield f, j == 0 and (k > 0 or i > 0), k == 0 and i == 0 and j == 0


def same():
    for c in CLIPS:
        n, pos, first = int(cv2.VideoCapture(c).get(cv2.CAP_PROP_FRAME_COUNT)), 0, True
        while pos + 45 <= n:
            for j, f in enumerate(frames(c, pos, 45)):
                yield f, j == 0 and not first, j == 0 and first
            pos, first = pos + 45 + 240, False


@torch.no_grad()
def features(stream):  # -> rows (d, median d, correlation, e, median e, is_cut)
    rows, prev = [], None
    for f, cut, new in stream:
        q = quarter(f)
        th = F.avg_pool2d(q, 4)[0].cpu().numpy()
        if new:
            prev, recent_d, recent_e = None, deque(maxlen=30), deque(maxlen=30)
        if prev is not None:
            pq, pth = prev
            d = float(np.abs(th - pth).mean() * 255)
            _, flow, _ = net.coarse_to_fine(pq, q)
            e = float((warp(pq, flow[:, :2]) - warp(q, flow[:, 2:])).abs().mean() * 255)
            md = float(np.median(recent_d)) if recent_d else d
            me = float(np.median(recent_e)) if recent_e else e
            recent_d.append(d)
            recent_e.append(e)
            rows.append((d, md, cv2.compareHist(hist(pth), hist(th), cv2.HISTCMP_CORREL), e, me, cut))
        prev = (q, th)
    return np.array(rows)


import os
CACHE = "out/cut_features.npz"  # the features take ~15 min; rule sweeps then take seconds
if os.path.exists(CACHE):
    z = np.load(CACHE)
    streams = {"clips": z["clips"], "other games": z["other"], "same game": z["same"]}
else:
    streams = {"clips": features(plain()), "other games": features(other()), "same game": features(same())}
    np.savez(CACHE, clips=streams["clips"], other=streams["other games"], same=streams["same game"])
for name, f in streams.items():
    cut = f[:, 5] == 1
    print(f"{name:12}: {len(f)} pairs, {int(cut.sum())} cuts;  warp disagreement e: median {np.median(f[~cut, 3]):.2f}, "
          f"p99.9 {np.percentile(f[~cut, 3], 99.9):.2f}, max {f[~cut, 3].max():.2f} on non-cuts" +
          (f"; cuts median {np.median(f[cut, 3]):.2f}, min {f[cut, 3].min():.2f}" if cut.any() else ""))


def score(fire):
    out = []
    for f in streams.values():
        fi, cut = fire(f), f[:, 5] == 1
        out += [int((fi & cut).sum()), int((fi & ~cut).sum())]
    return out


def show(name, s):
    print(f"  {name:44}  clips FA {s[1]:2}   other games {s[2]:3} hit {s[3]} FA   same game {s[4]:2} hit {s[5]} FA")


print("\n[hits / false alarms per stream; other games has 101 cuts, same game 40]")
thumb_rule = lambda f: (f[:, 0] > 25) & (f[:, 0] > 4 * f[:, 1] + 2) & (f[:, 2] < 0.5)
show("current thumbnail rule", score(thumb_rule))
best = []
for e_min, mult, add in itertools.product([4, 6, 8, 10, 12, 15, 20], [2, 3, 4, 6], [0, 2, 4]):
    rule = lambda f, e_min=e_min, mult=mult, add=add: (f[:, 3] > e_min) & (f[:, 3] > mult * f[:, 4] + add)
    best.append((score(rule), f"e > {e_min}, e > {mult}*median_e + {add}"))
    rule_or = lambda f, r=rule: r(f) | thumb_rule(f)
    best.append((score(rule_or), f"(e > {e_min}, e > {mult}*med + {add}) or thumbnail"))
for max_fa in (0, 1, 2, 3, 5):  # false alarms allowed across the plain clips + both spliced streams
    ok = [b for b in best if b[0][1] + b[0][3] + b[0][5] <= max_fa]
    print(f"best with <= {max_fa} false alarms in total ({len(ok)} rules):")
    for s, name in sorted(ok, key=lambda b: (-b[0][4], -b[0][2]))[:4]:
        show(name, s)

# where the hardest same-game cuts and the worst normal frames sit, in (e, median e) terms
f = streams["same game"]
cut = f[:, 5] == 1
print("\nsame-game cuts, lowest e first (e, median e, d, corr):")
for i in np.argsort(f[cut, 3])[:12]:
    r = f[cut][i]
    print(f"  e {r[3]:6.2f}  med e {r[4]:5.2f}  ratio {r[3] / max(r[4], 0.1):5.1f}   d {r[0]:5.1f}  corr {r[2]:.2f}")
for name in ("clips", "other games"):
    f = streams[name]
    nc = f[:, 5] == 0
    print(f"{name}: non-cuts with the highest e / median e ratio:")
    ratio = f[nc, 3] / np.maximum(f[nc, 4], 0.1)
    for i in np.argsort(-ratio)[:5]:
        r = f[nc][i]
        print(f"  e {r[3]:6.2f}  med e {r[4]:5.2f}  ratio {ratio[i]:5.1f}   d {r[0]:5.1f}  corr {r[2]:.2f}")
