# app_check.py: is the C++ app's generated frame the same as the Python pipeline's? Reads the (A, middle, B) sets
# that `framegen ... dump` saved to out/ (raw BGRA 1920x1080) and compares the app's middle frame with fp32 PyTorch
# (same checkpoint, flow at 1/4) on the same A and B. Catches channel-order, padding, layout and rounding bugs.
#   py -3.12 app_check.py [ckpt_game/best.pt]
import glob, sys
import numpy as np, torch
import torch.nn.functional as F
import train

H, W = 1080, 1920
net = train.load_net(sys.argv[1] if len(sys.argv) > 1 else "ckpt_game/best.pt").eval()
read = lambda p: np.fromfile(p, np.uint8).reshape(H, W, 4)
to_gpu = lambda f: F.pad(torch.from_numpy(f[..., :3].copy()).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, 8), mode="replicate")
psnr = lambda a, b: 10 * np.log10(255**2 / max(np.mean((a.astype(np.float64) - b) ** 2), 1e-10))

sets = sorted(glob.glob("out/dump*_mid.bgra"))
if not sets:
    raise SystemExit("no out/dump*_mid.bgra: run `framegen \"<title>\" 10 dump` first")
for mid_path in sets:
    a, mid, b = (read(mid_path.replace("_mid", s)) for s in ("_a", "_mid", "_b"))
    with torch.no_grad():
        ref = net(to_gpu(a), to_gpu(b), 0.25)[-1][..., :H, :]
    ref = (ref.clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    app = mid[..., :3]
    blend = ((a[..., :3].astype(np.uint16) + b[..., :3]) / 2).round().astype(np.uint8)
    print(f"{mid_path}: app vs PyTorch {psnr(app, ref):.2f} dB, max diff {np.abs(app.astype(int) - ref).max()}, "
          f"alpha {np.unique(mid[..., 3])}; for scale: app vs blend {psnr(app, blend):.2f} dB, A vs B {psnr(a[..., :3], b[..., :3]):.2f} dB")
