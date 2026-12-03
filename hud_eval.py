# hud_eval.py: does a static-pixel mask fix HUD wobble without hurting anything? Replays each 60 fps clip as the app would
# see a 30 fps game (real frames A = f[j-2], B = f[j]; the real middle f[j-1] is the truth) and, on every clean triplet,
# compares the generated middle with and without the mask: where a pixel has changed by at most TOL (max over channels,
# out of 255) between consecutive real frames for N real frames in a row (about 1 s), show the plain blend of A and B
# there instead (no warp).
# Scores: whole-frame PSNR (must not drop), the worst 1% of frames, PSNR inside the "truly static" region (pixels within
# TOL over +-1 s of 60 fps frames, future included, so the mask isn't grading itself), and mask coverage.
#   python hud_eval.py <ckpt> [clip glob] [TOL] [N]
import glob, sys
from collections import deque
import cv2, numpy as np, torch
import train, multi_eval
from multi_eval import middle, to_gpu, clean

ckpt = sys.argv[1]
clips = sorted(glob.glob(sys.argv[2] if len(sys.argv) > 2 else "clips/*.mp4"))
TOL, N = (int(sys.argv[3]) if len(sys.argv) > 3 else 8), (int(sys.argv[4]) if len(sys.argv) > 4 else 30)
WIN = 60  # +-1 s of 60 fps frames for the truly-static region
multi_eval.net = train.load_net(ckpt).eval()


def psnr_px(p, g, sel=None):  # PSNR of 8-bit-rounded frames, optionally only on the pixels in sel (H x W bool)
    d = ((p[0, :, :1080].clamp(0, 1) * 255).round() - (g[0, :, :1080] * 255).round()).pow(2).mean(0)
    mse = (d[sel].mean() if sel is not None else d.mean()).item()
    return 10 * np.log10(255**2 / max(mse, 1e-3))


def still(a, b):  # uint8 HWC GPU frames -> H x W bool: every channel within TOL
    return (a.int() - b.int()).abs().amax(2) <= TOL


for clip in clips:
    cap = cv2.VideoCapture(clip)
    D = 2 * WIN + 4                  # frames kept: the triplet under test sits WIN frames behind the newest
    fr = deque(maxlen=D)             # (k, cpu frame, gpu uint8 frame)
    steps = deque(maxlen=D)          # still(f[k-1], f[k]) for the newest frames
    runs = deque(maxlen=D)           # app's run length on B's 30 fps stream as of frame k (uint8, saturating)
    run = [torch.zeros(1080, 1920, device="cuda", dtype=torch.int16) for _ in range(2)]
    rows, k = [], -1
    while True:
        ok, f = cap.read()
        if not ok:
            break
        k += 1
        g8 = torch.from_numpy(f).cuda()
        fr.append((k, f, g8))
        steps.append(still(fr[-2][2], g8) if k >= 1 else torch.zeros(1080, 1920, dtype=torch.bool, device="cuda"))
        if k >= 2:
            r = run[k % 2]
            r.copy_(torch.where(still(fr[-3][2], g8), (r + 1).clamp(max=1000), torch.zeros_like(r)))
        runs.append(run[k % 2].clamp(max=255).to(torch.uint8))
        if len(fr) < D:
            continue
        # triplet with B = f[j], j = k - WIN; truth window: steps f[j-1-WIN+1 .. j-1+WIN]
        ib = D - 1 - WIN                  # deque index of B
        (_, fa, _), (_, fm, _), (j, fb, _) = fr[ib - 2], fr[ib - 1], fr[ib]
        if not clean([fa, fm, fb]):
            continue
        a, m, b = to_gpu(fa), to_gpu(fm), to_gpu(fb)
        with torch.no_grad():
            g = middle(a, b)
        mask = runs[ib] >= N
        gm = g.clone()
        # still pixels: the plain blend of the two real frames (no warp); equals either frame where they're identical,
        # and is the right midpoint where a pixel drifts slowly (showing B there cost Forza's cockpit -0.03 dB)
        gm[:, :, :1080] = torch.where(mask[None, None], (a[:, :, :1080] + b[:, :, :1080]) / 2, g[:, :, :1080])
        im = ib - 1                        # deque index of the middle frame
        truth = torch.stack([steps[i] for i in range(im - WIN + 1, im + WIN + 1)]).all(0)
        has = bool(truth.any())
        rows.append((psnr_px(g, m), psnr_px(gm, m), psnr_px(g, m, truth) if has else np.nan,
                     psnr_px(gm, m, truth) if has else np.nan, mask.float().mean().item(), truth.float().mean().item()))
    r = np.array(rows)
    base, msk = r[:, 0], r[:, 1]
    worst = np.argsort(base)[: max(1, len(r) // 100)]
    tr = ~np.isnan(r[:, 2])
    print(f"{clip}: {len(r)} clean triplets, TOL {TOL}, N {N} real frames")
    print(f"   whole frame   base {base.mean():.3f}  masked {msk.mean():.3f} dB  ({msk.mean() - base.mean():+.3f}); "
          f"frames worse by >0.05 dB: {(msk - base < -0.05).sum()}, worst {np.min(msk - base):+.3f} dB")
    print(f"   worst 1%      base {base[worst].mean():.3f}  masked {msk[worst].mean():.3f} dB")
    print(f"   truly static  base {r[tr, 2].mean():.2f}  masked {r[tr, 3].mean():.2f} dB  (region = {100 * r[:, 5].mean():.1f}% of the frame)")
    print(f"   mask covers   mean {100 * r[:, 4].mean():.1f}%  max {100 * r[:, 4].max():.1f}% of the frame", flush=True)
