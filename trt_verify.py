# trt_verify.py: check a prebuilt TensorRT flow engine + fused CUDA tail on EVERY triplet of every clip in clips/,
# by PSNR of the generated middle frame against the REAL middle frame, next to fp32 PyTorch (pure PyTorch tail) and blend.
# Windows (x64 Native Tools env, TORCH_EXTENSIONS_DIR outside AppData for Store Python):
#   py -3.12 trt_verify.py [flow_fp16_s0.25.engine] [ckpt_game/best.pt] [max_triplets_per_clip] [clip glob]
# engine flow/mask are pre-filled with NaN every frame so stale or uninitialised output can't hide.
import glob, os, sys
import cv2, numpy as np, tensorrt as trt, torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
import train

ENGINE = sys.argv[1] if len(sys.argv) > 1 else "flow_fp16_s0.25.engine"
CKPT = sys.argv[2] if len(sys.argv) > 2 else "ckpt_game/best.pt"
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
CLIPS = sys.argv[4] if len(sys.argv) > 4 else "clips/*.mp4"
H, W, SCALE = 1088, 1920, 0.25

fused = load("fused_warp", ["fused_warp_ext.cpp", "fused_warp.cu"],
             extra_cuda_cflags=["-O3"] + (["-Xcompiler", "/Zc:preprocessor"] if os.name == "nt" else []))
net = train.load_net(CKPT).eval()  # train.FUSED stays None: the reference uses PyTorch's own warp

engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(ENGINE, "rb").read())
ctx = engine.create_execution_context()
x0, x1 = torch.empty(1, 3, H, W, device="cuda"), torch.empty(1, 3, H, W, device="cuda")
flow_t, mask_t = torch.empty(1, 4, H // 4, W // 4, device="cuda"), torch.empty(1, 1, H // 4, W // 4, device="cuda")
small_in = engine.get_tensor_shape("i0")[2] != H  # app engines (export_onnx.py) take the frames already at 1/4 res
e0, e1 = (torch.empty(1, 3, H // 4, W // 4, device="cuda") for _ in range(2)) if small_in else (x0, x1)
for name, t in (("i0", e0), ("i1", e1), ("flow", flow_t), ("mask", mask_t)):
    ctx.set_tensor_address(name, t.data_ptr())
stream = lambda: torch.cuda.current_stream().cuda_stream

to_gpu = lambda f: torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255  # BGR uint8 -> 1x3x1080x1920
pad = lambda t: F.pad(t, (0, 0, 0, H - t.shape[2]), mode="replicate")
small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def ms(fn):  # copy of check_warp.ms (importing check_warp runs its Linux-only build)
    for _ in range(20):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(100):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 100


def psnr(pred, gt):  # like cv2.PSNR on the uint8 frame: round to 8 bit, crop the padding
    mse = ((pred[..., :gt.shape[2], :].clamp(0, 1) * 255).round() - gt * 255).pow(2).mean().item()
    return 10 * np.log10(255**2 / max(mse, 1e-3))


total_nan = 0
for clip in sorted(glob.glob(CLIPS)):
    cap = cv2.VideoCapture(clip)
    win, rows = [], []  # rows: (engine dB, fp32 dB, blend dB, clean)
    n_nan = 0
    while len(rows) < LIMIT:
        ok, f = cap.read()
        if not ok:
            break
        win.append(f)
        if len(win) < 3:
            continue
        a, gt, b = win
        win = win[1:]
        s = [small(x) for x in (a, gt, b)]
        d0, d1 = np.abs(s[1] - s[0]).mean(), np.abs(s[2] - s[1]).mean()
        clean = not (min(d0, d1) < 0.3 or max(d0, d1) > 4 * min(d0, d1) + 5)  # aaa_eval.py rule: no duplicate, no cut

        ta, tg, tb = to_gpu(a), to_gpu(gt), to_gpu(b)
        x0.copy_(pad(ta)), x1.copy_(pad(tb))
        if small_in:
            e0.copy_(train.resize(x0, SCALE)), e1.copy_(train.resize(x1, SCALE))
        flow_t.fill_(float("nan")), mask_t.fill_(float("nan"))
        ctx.execute_async_v3(stream())
        if not (torch.isfinite(flow_t).all() and torch.isfinite(mask_t).all()):
            n_nan += 1
            continue
        out = fused.fused_warp(x0, x1, flow_t, mask_t)
        with torch.no_grad():
            ref = net(x0, x1, SCALE)[-1]
        rows.append((psnr(out, tg), psnr(ref, tg), psnr((ta + tb) / 2, tg), clean))
    total_nan += n_nan

    r = np.array(rows, dtype=np.float64)
    c = r[r[:, 3] == 1]
    delta = r[:, 0] - r[:, 1]
    i = int(delta.argmin())
    print(f"{clip}: {len(r)} triplets ({len(c)} clean), NaN {n_nan}")
    print(f"   clean mean PSNR   engine {c[:, 0].mean():.3f}  fp32 {c[:, 1].mean():.3f}  blend {c[:, 2].mean():.3f} dB")
    print(f"   engine - fp32     mean {delta.mean():+.4f} dB, worst frame {delta[i]:+.3f} dB (triplet {i}), "
          f"frames worse by >0.5 dB: {(delta < -0.5).sum()}", flush=True)
    for k in np.flatnonzero(delta < -0.5):
        print(f"     triplet {k:5d} (t={k / 60:6.2f} s)  engine {r[k, 0]:.2f}  fp32 {r[k, 1]:.2f}  blend {r[k, 2]:.2f} dB  "
              f"{'clean' if r[k, 3] else 'cut/duplicate'}")

print(f"\nNaN triplets in total: {total_nan}")
print(f"TensorRT network only          {ms(lambda: ctx.execute_async_v3(stream())):.2f} ms")
print(f"TensorRT network + fused tail  {ms(lambda: (ctx.execute_async_v3(stream()), fused.fused_warp(x0, x1, flow_t, mask_t))):.2f} ms"
      f"   ({ENGINE}, 1080p, {torch.cuda.get_device_name(0)})")
