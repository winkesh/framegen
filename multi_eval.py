# multi_eval.py: can our t = 1/2 net make 3x and 4x frame generation? On every window of 60 fps clips, take real frames
# f0 and fS (S = 3 or 4, so the base rate is 60/S fps) and generate the S-1 frames between them; PSNR against the real
# in-between frames. Methods:
#   blend      (1-t) f0 + t fS, for scale
#   scaled     one network run on (f0, fS); its t=1/2 flows are scaled linearly to time t (f_t0 = 2t f_h0,
#              f_t1 = 2(1-t) f_h1) and the blend mask leans toward the nearer frame. One run per real frame + a warp each.
#   recursive  (S = 4 only) middle first, then the middle of each half: 3 runs, two of them from a generated frame
# S = 2 (the normal 2x, t = 1/2) is scored too, as the reference. Windows with a cut or duplicate (aaa_eval rule on
# consecutive frames) are skipped. Pure PyTorch fp32, so it runs anywhere (idi).
#   python multi_eval.py <ckpt> [clip glob]
import glob, sys
from collections import defaultdict
import cv2, numpy as np, torch
import torch.nn.functional as F
import train
from train import resize, warp

H, SCALE = 1088, 0.25
net = None  # set by main, or by an importer (app_check.py)

to_gpu = lambda f: F.pad(torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, H - f.shape[0]), mode="replicate")
small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def psnr(pred, gt):
    mse = ((pred[..., :1080, :].clamp(0, 1) * 255).round() - (gt[..., :1080, :] * 255).round()).pow(2).mean().item()
    return 10 * np.log10(255**2 / max(mse, 1e-3))


@torch.no_grad()
def flows(x0, x1):  # the net's t = 1/2 flows (to x0, to x1) and mask logit, upsampled to full res
    _, flow, mask = net.coarse_to_fine(resize(x0, SCALE), resize(x1, SCALE))
    return resize(flow, 1 / SCALE) / SCALE, resize(mask, 1 / SCALE)


def at(x0, x1, flow, mask, t):  # the frame at time t from the t = 1/2 flows
    m = torch.sigmoid(mask)
    m = (1 - t) * m / ((1 - t) * m + t * (1 - m))  # equals m at t = 1/2; leans toward the nearer real frame
    return m * warp(x0, flow[:, :2] * 2 * t) + (1 - m) * warp(x1, flow[:, 2:] * 2 * (1 - t))


def middle(x0, x1):
    return at(x0, x1, *flows(x0, x1), 0.5)


def clean(window):
    s = [small(f) for f in window]
    d = [np.abs(b - a).mean() for a, b in zip(s, s[1:])]
    return not (min(d) < 0.3 or max(d) > 4 * min(d) + 5)


def main():
    global net
    ckpt = sys.argv[1]
    clips = sys.argv[2] if len(sys.argv) > 2 else "clips/*.mp4"
    net = train.load_net(ckpt).eval()
    scores = defaultdict(list)  # (S, method, k) -> PSNRs
    for clip in sorted(glob.glob(clips)):
        frames, n_win = [], defaultdict(int)
        cap = cv2.VideoCapture(clip)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
            if len(frames) < 5:
                continue
            for S in (2, 3, 4):  # every window ending here; frames[-S-1] .. frames[-1]
                win = frames[-S - 1:]
                if not clean(win):
                    continue
                n_win[S] += 1
                x = [to_gpu(f) for f in win]
                flow, mask = flows(x[0], x[S])
                for k in range(1, S):
                    t = k / S
                    scores[(S, "blend", k)].append(psnr((1 - t) * x[0] + t * x[S], x[k]))
                    scores[(S, "scaled", k)].append(psnr(at(x[0], x[S], flow, mask, t), x[k]))
                if S == 4:
                    mid = at(x[0], x[4], flow, mask, 0.5)
                    scores[(4, "recursive", 1)].append(psnr(middle(x[0], mid), x[1]))
                    scores[(4, "recursive", 2)].append(psnr(mid, x[2]))
                    scores[(4, "recursive", 3)].append(psnr(middle(mid, x[4]), x[3]))
            frames = frames[-4:]
        print(f"{clip}: clean windows 2x {n_win[2]}, 3x {n_win[3]}, 4x {n_win[4]}", flush=True)

    print(f"\n{ckpt}: mean PSNR vs the real in-between frames (all clips)")
    for S in (2, 3, 4):
        print(f"  {S}x from {60 // S} fps:")
        for method in ("blend", "scaled", "recursive"):
            per = [np.mean(scores[(S, method, k)]) for k in range(1, S) if scores[(S, method, k)]]
            if per:
                ts = "  ".join(f"t={k}/{S} {p:.2f}" for k, p in zip(range(1, S), per))
                print(f"    {method:9}  mean {np.mean(per):.2f} dB   {ts}")


if __name__ == "__main__":
    main()