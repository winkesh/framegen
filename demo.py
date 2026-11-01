# demo.py: double a 1080p60 clip to 120fps with the TensorRT engine + fused CUDA tail
#   PATH=~/.venvs/framegen/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6 ~/.venvs/framegen/bin/python demo.py clips/x.mp4 [0.25|0.5] [start_s] [dur_s]
#   -> out/<name>_120fps.mp4            every original frame + a generated one in between
#   -> out/<name>_compare_slowmo.mp4    1/4 speed, left: original 60fps, right: ours 120fps
# needs flow_fp32_s<scale>.engine from trt_build.py
import os, sys, time
from collections import deque
import cv2, numpy as np, tensorrt as trt, torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

H, W = 1088, 1920  # engine input: 1080p padded to a multiple of 16
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
h, w = int(H * SCALE), int(W * SCALE)
fused = load("fused_warp", ["fused_warp_ext.cpp", "fused_warp.cu"], extra_cuda_cflags=["-O3", "-ccbin", "/usr/bin/g++-13"])
engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(f"flow_fp32_s{SCALE}.engine", "rb").read())
ctx = engine.create_execution_context()
x0, x1 = torch.empty(1, 3, H, W, device="cuda"), torch.empty(1, 3, H, W, device="cuda")
flow, mask = torch.empty(1, 4, h, w, device="cuda"), torch.empty(1, 1, h, w, device="cuda")
for name, t in (("i0", x0), ("i1", x1), ("flow", flow), ("mask", mask)):
    ctx.set_tensor_address(name, t.data_ptr())
# NOTE: fp32 engine on purpose. The fp16 engine (TensorRT 11.4) gave NaN / wrong flow on ~half of real frames
# (the black boxes); see trt_build.py.


def upload(dst, frame):  # BGR uint8 1080x1920 -> padded float in [0, 1], bottom 8 rows replicated
    t = torch.from_numpy(frame).cuda().permute(2, 0, 1).float().div_(255)
    dst[0, :, :1080] = t
    dst[0, :, 1080:] = t[:, -1:]


recent = deque(maxlen=30)  # frame-to-frame motion of the last 30 pairs


def hist(t):  # hue/saturation histogram of a 1/16 thumbnail
    hsv = cv2.cvtColor((t[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_BGR2HSV)
    return cv2.normalize(cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]), None).flatten()


def is_cut():
    # scene cut / menu / teleport: interpolating across it gives a ghosted double image, so show the real frame instead.
    # 1) motion jump on a 1/16 thumbnail far above recent motion, AND 2) the colours changed (histogram correlation
    # < 0.5). A fast camera turn passes 1) but keeps its colours. Measured (cut_probe.py): Minecraft single take,
    # 30k pairs: motion alone fired 254x, both 26x (menus/deaths); Valorant edit: 89 -> 22 (real cuts).
    t0, t1 = F.avg_pool2d(x0, 16), F.avg_pool2d(x1, 16)
    d = (t1 - t0).abs().mean().item() * 255
    med = float(np.median(recent)) if recent else d
    recent.append(d)
    if not (d > 25 and d > 4 * med + 2):
        return False
    return cv2.compareHist(hist(t0), hist(t1), cv2.HISTCMP_CORREL) < 0.5  # only computed on the rare motion jumps


def middle():
    if is_cut():
        return None
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    out = fused.fused_warp(x0, x1, flow, mask)
    return np.ascontiguousarray((out[0, :, :1080].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())


def label(img, text):
    small = cv2.resize(img, (960, 540))
    cv2.putText(small, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(small, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return small


src = sys.argv[1]
name = os.path.splitext(os.path.basename(src))[0]
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS)
START = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
DUR = float(sys.argv[4]) if len(sys.argv) > 4 else float("inf")
if START:
    cap.set(cv2.CAP_PROP_POS_MSEC, START * 1000)
    name += f"_{int(START)}s"
max_pairs = DUR * fps
os.makedirs("out", exist_ok=True)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out2x = cv2.VideoWriter(f"out/{name}_120fps.mp4", fourcc, 2 * fps, (1920, 1080))
slow = cv2.VideoWriter(f"out/{name}_compare_slowmo.mp4", fourcc, fps / 2, (1920, 540))  # 2x frames at fps/2 = 1/4 speed

ok, prev = cap.read()
upload(x0, prev)
gen_ms, cuts = [], 0
while len(gen_ms) + cuts < max_pairs:
    ok, cur = cap.read()
    if not ok:
        break
    upload(x1, cur)
    t0 = time.perf_counter()
    mid = middle()
    if mid is None:  # cut: repeat the earlier real frame (the cut lands half a frame later, no ghosting)
        mid, cuts = prev, cuts + 1
    else:
        gen_ms.append((time.perf_counter() - t0) * 1000)
    # left half repeats each original frame (what 60fps looks like), right half shows original + generated
    for frame, left in ((prev, prev), (mid, prev)):
        out2x.write(frame)
        slow.write(np.hstack([label(left, "original 60fps"), label(frame, "ours 120fps")]))
    x0.copy_(x1)
    prev = cur
out2x.write(prev)
slow.write(np.hstack([label(prev, "original 60fps"), label(prev, "ours 120fps")]))
out2x.release()
slow.release()
g = np.array(gen_ms[10:])  # skip warm-up
print(f"{name} @ flow {SCALE}: {len(gen_ms)} generated frames, {cuts} cuts passed through, {g.mean():.2f} ms mean / "
      f"{np.percentile(g, 99):.2f} ms p99 each (incl. GPU->CPU copy)  -> out/{name}_120fps.mp4, out/{name}_compare_slowmo.mp4")
