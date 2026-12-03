# app_check.py: is the C++ app's generated frame the same as the Python pipeline's? Reads the sets that
# `framegen ... dump` saved to out/ (raw BGRA 1920x1080): A, B and either the middle (_mid, 2x) or the frames at
# t = j/k (_tjofk, FRAMEGEN_MULT=k), and compares each generated frame with fp32 PyTorch (same checkpoint, flow at 1/4)
# on the same A and B, other t by multi_eval.py's flow scaling. Catches channel-order, padding, layout and rounding bugs.
#   python app_check.py [ckpt_game/best.pt]
import glob, re, sys
import numpy as np, torch
import torch.nn.functional as F
import train
import multi_eval
from multi_eval import at, flows

H, W = 1080, 1920
multi_eval.net = train.load_net(sys.argv[1] if len(sys.argv) > 1 else "ckpt_game/best.pt").eval()
read = lambda p: np.fromfile(p, np.uint8).reshape(H, W, 4)
to_gpu = lambda f: F.pad(torch.from_numpy(f[..., :3].copy()).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, 8), mode="replicate")
psnr = lambda a, b: 10 * np.log10(255**2 / max(np.mean((a.astype(np.float64) - b) ** 2), 1e-10))

gens = sorted(glob.glob("out/dump*_mid.bgra") + glob.glob("out/dump*_t*of*.bgra"))
if not gens:
    raise SystemExit("no out/dump*_mid.bgra or out/dump*_t*of*.bgra: run `framegen \"<title>\" 10 dump` first")
for path in gens:
    m = re.search(r"(out/dump\d+)_(mid|t(\d+)of(\d+))\.bgra", path.replace("\\", "/"))
    base, t = m.group(1), 0.5 if m.group(2) == "mid" else int(m.group(3)) / int(m.group(4))
    a, gen, b = read(base + "_a.bgra"), read(path), read(base + "_b.bgra")
    x0, x1 = to_gpu(a), to_gpu(b)
    with torch.no_grad():
        ref = at(x0, x1, *flows(x0, x1), t)[..., :H, :]
    ref = (ref.clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    app = gen[..., :3]
    blend = ((1 - t) * a[..., :3] / 255 + t * b[..., :3] / 255) * 255
    blend = np.floor(blend + 0.5).astype(np.uint8)  # the warp kernel's to_u8 rounding
    still = np.fromfile(base + "_still.u8", np.uint8).reshape(H, W).astype(bool) if glob.glob(base + "_still.u8") else None
    if still is not None:  # still pixels are the plain blend in the app (gen.cu), so in the reference too
        ref[still] = blend[still]
    print(f"{path}: t={t:.3f}  app vs PyTorch {psnr(app, ref):.2f} dB, max diff {np.abs(app.astype(int) - ref).max()}, "
          f"alpha {np.unique(gen[..., 3])}; for scale: app vs blend {psnr(app, blend):.2f} dB, A vs B {psnr(a[..., :3], b[..., :3]):.2f} dB"
          + (f"; still pixels {100 * still.mean():.1f}%, app vs blend there: max diff "
             f"{np.abs(app[still].astype(int) - blend[still]).max() if still.any() else 0}" if still is not None else ""))
