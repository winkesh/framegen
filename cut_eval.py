# cut_eval.py: does a model ghost at scene cuts? On real clip frames, pairs (A, B) that are a cut: B from another clip
# ("other games") or from the same clip 4 s later ("same game", like cutscene cuts). There is no real middle frame; the
# clean answer is A, so score the generated middle against A (higher = cleaner; a 50/50 ghost scores like the blend).
# Also scores normal triplets (real middle frame) so a cleaner cut can't hide a loss in ordinary motion.
#   python cut_eval.py <ckpt> [<ckpt> ...]
import glob, sys
import cv2, numpy as np, torch
import torch.nn.functional as F
import train
import multi_eval
from multi_eval import at, flows

H = 1088
CLIPS = sorted(glob.glob("clips_laptop/*.mp4") or glob.glob("clips/*.mp4"))
to_gpu = lambda f: F.pad(torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, H - f.shape[0]), mode="replicate")


def psnr(p, g):
    mse = ((p[..., :1080, :].clamp(0, 1) * 255).round() - (g[..., :1080, :] * 255).round()).pow(2).mean().item()
    return 10 * np.log10(255**2 / max(mse, 1e-3))


def read(path, idx):
    cap, out = cv2.VideoCapture(path), {}
    for i in range(max(idx) + 1):
        ok, f = cap.read()
        if not ok:
            break
        if i in idx:
            out[i] = f
    return out


# fixed sample: every 97th frame of each clip, its normal triplet, its same-clip partner 240 frames later, and the
# matching frame of the next clip
frames = {}
for c in CLIPS:
    n = int(cv2.VideoCapture(c).get(cv2.CAP_PROP_FRAME_COUNT))
    starts = list(range(0, n - 245, 97))
    frames[c] = (starts, read(c, set(starts) | {s + 1 for s in starts} | {s + 2 for s in starts} | {s + 240 for s in starts}))

for ckpt in sys.argv[1:]:
    multi_eval.net = train.load_net(ckpt).eval()
    normal, same, other, blend_same, blend_other = [], [], [], [], []
    with torch.no_grad():
        for ci, c in enumerate(CLIPS):
            starts, fr = frames[c]
            nxt_starts, nxt = frames[CLIPS[(ci + 1) % len(CLIPS)]]
            for k, s in enumerate(starts):
                if s + 240 not in fr or s + 2 not in fr:
                    continue
                a, m, b = to_gpu(fr[s]), to_gpu(fr[s + 1]), to_gpu(fr[s + 2])
                normal.append(psnr(at(a, b, *flows(a, b), 0.5), m))
                for target, pool, bl in ((to_gpu(fr[s + 240]), same, blend_same),
                                         (to_gpu(nxt[nxt_starts[k % len(nxt_starts)]]), other, blend_other)):
                    pool.append(psnr(at(a, target, *flows(a, target), 0.5), a))
                    bl.append(psnr((a + target) / 2, a))
    print(f"{ckpt}: normal middles {np.mean(normal):.2f} dB (n={len(normal)});  cuts, output vs clean A: same game "
          f"{np.mean(same):.2f} dB, other games {np.mean(other):.2f} dB  (a 50/50 ghost: {np.mean(blend_same):.2f} / "
          f"{np.mean(blend_other):.2f}; a clean A is 60+)", flush=True)
