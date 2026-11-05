# nvof_eval.py: can the GPU's optical flow hardware (NVOFA, nvof.dll) replace our flow net? On EVERY triplet of every
# clip: forward + backward hardware flow (A->B, B->A, consecutive sessions so temporal hints stay valid), the linear
# middle-frame flows f_t0 = (F10 - F01) / 4, f_t1 = (F01 - F10) / 4, fused_warp with an even 50/50 blend (the hardware
# gives no occlusion mask). PSNR against the REAL middle frame, next to our TensorRT net + fused tail and the plain blend.
# Windows (x64 Native Tools env, C:\TensorRT\bin on PATH, TORCH_EXTENSIONS_DIR outside AppData):
#   nvcc -O3 -shared -o nvof.dll nvof.cu -Ithird_party/NVOFA -lcuda
#   py -3.12 nvof_eval.py [perf 5|10|20] [grid 1|2|4] [max_triplets_per_clip] [engine]
import ctypes, glob, os, sys
import cv2, numpy as np, tensorrt as trt, torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
import train

PERF = int(sys.argv[1]) if len(sys.argv) > 1 else 5
GRID = int(sys.argv[2]) if len(sys.argv) > 2 else 4
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
ENGINE = sys.argv[4] if len(sys.argv) > 4 else "flow_fp16_s0.25_in4.engine"
H, W, HP = 1080, 1920, 1088

fused = load("fused_warp", ["fused_warp_ext.cpp", "fused_warp.cu"], extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"])
torch.zeros(1, device="cuda")  # make PyTorch's CUDA context current for nvof_create
dll = ctypes.CDLL(os.path.abspath("nvof.dll"))
dll.nvof_create.restype = ctypes.c_void_p
dll.nvof_create.argtypes = [ctypes.c_int] * 5
dll.nvof_run.argtypes = [ctypes.c_void_p] * 5 + [ctypes.POINTER(ctypes.c_float)]
fwd, bwd = (dll.nvof_create(W, H, GRID, PERF, 1) for _ in range(2))
if not fwd or not bwd:
    raise SystemExit("nvof_create failed")
oh, ow = (H + GRID - 1) // GRID, (W + GRID - 1) // GRID
f01, f10 = (torch.empty(oh, ow, 2, dtype=torch.int16, device="cuda") for _ in range(2))
stream = lambda: torch.cuda.current_stream().cuda_stream
ms = ctypes.c_float()


def hw_flow(sess, inp, ref, out):
    if dll.nvof_run(sess, inp.data_ptr(), ref.data_ptr(), out.data_ptr(), stream(), ctypes.byref(ms)):
        raise SystemExit("nvof_run failed")
    return ms.value


engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(ENGINE, "rb").read())
ctx = engine.create_execution_context()
x0, x1 = torch.empty(1, 3, HP, W, device="cuda"), torch.empty(1, 3, HP, W, device="cuda")
e0, e1 = torch.empty(1, 3, HP // 4, W // 4, device="cuda"), torch.empty(1, 3, HP // 4, W // 4, device="cuda")
flow_t, mask_t = torch.empty(1, 4, HP // 4, W // 4, device="cuda"), torch.empty(1, 1, HP // 4, W // 4, device="cuda")
for name, t in (("i0", e0), ("i1", e1), ("flow", flow_t), ("mask", mask_t)):
    ctx.set_tensor_address(name, t.data_ptr())
zero_mask = torch.zeros(1, 1, oh, ow, device="cuda")  # sigmoid(0) = even blend

to_gpu = lambda f: (torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255).contiguous()
bgra = lambda f: torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2BGRA)).cuda()
pad = lambda t: F.pad(t, (0, 0, 0, HP - t.shape[2]), mode="replicate")
small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def psnr(pred, gt):
    mse = ((pred[..., :gt.shape[2], :].clamp(0, 1) * 255).round() - gt * 255).pow(2).mean().item()
    return 10 * np.log10(255**2 / max(mse, 1e-3))


print(f"NVOFA perf {PERF} grid {GRID}, net {ENGINE}, {torch.cuda.get_device_name(0)}")
hw_ms = []
for clip in sorted(glob.glob("clips/*.mp4")):
    cap = cv2.VideoCapture(clip)
    win, rows = [], []  # rows: (nvofa dB, net dB, blend dB, clean)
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
        clean = not (min(d0, d1) < 0.3 or max(d0, d1) > 4 * min(d0, d1) + 5)  # aaa_eval.py rule

        ta, tg, tb = to_gpu(a), to_gpu(gt), to_gpu(b)
        ba, bb = bgra(a), bgra(b)
        hw_ms.append(hw_flow(fwd, ba, bb, f01) + hw_flow(bwd, bb, ba, f10))
        F01 = f01.permute(2, 0, 1)[None].float() / 32 / GRID  # full-res pixels -> grid pixels (fused_warp's flow unit)
        F10 = f10.permute(2, 0, 1)[None].float() / 32 / GRID
        flow = torch.cat(((F10 - F01) / 4, (F01 - F10) / 4), 1).contiguous()
        hw = fused.fused_warp(ta, tb, flow, zero_mask)

        x0.copy_(pad(ta)), x1.copy_(pad(tb))
        e0.copy_(train.resize(x0, 0.25)), e1.copy_(train.resize(x1, 0.25))
        flow_t.fill_(float("nan")), mask_t.fill_(float("nan"))
        ctx.execute_async_v3(stream())
        net = fused.fused_warp(x0, x1, flow_t, mask_t)
        rows.append((psnr(hw, tg), psnr(net, tg), psnr((ta + tb) / 2, tg), clean))

    r = np.array(rows, dtype=np.float64)
    c = r[r[:, 3] == 1]
    d = c[:, 0] - c[:, 1]
    print(f"{clip}: {len(r)} triplets ({len(c)} clean)")
    print(f"   clean mean PSNR   NVOFA {c[:, 0].mean():.3f}  net {c[:, 1].mean():.3f}  blend {c[:, 2].mean():.3f} dB")
    print(f"   NVOFA - net       mean {d.mean():+.3f} dB, NVOFA better on {(d > 0).mean() * 100:.0f}% of clean frames, "
          f"worse by >3 dB on {(d < -3).sum()}", flush=True)

h = np.array(hw_ms)
print(f"\nNVOFA hardware time per frame (A->B + B->A): median {np.median(h):.2f}  p95 {np.percentile(h, 95):.2f} ms")
