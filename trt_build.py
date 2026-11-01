# trt_build.py: export the flow network (1080p frames -> 1/4-res flow + mask) to ONNX, build a TensorRT engine
# for this GPU, verify it on EVERY frame pair of the clips in clips/, and time the full frame with the fused tail.
#   PATH=~/.venvs/framegen/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6 ~/.venvs/framegen/bin/python trt_build.py [fp32|fp16] [0.25|0.5] [ckpt]
#   -> flow_<prec>_s<scale>.engine   (0.25 = performance mode, 0.5 = quality mode)
# fp16 is NOT safe with TensorRT 11.4 on the 3050: NaN / >1 px wrong flow on ~half of real game frames
# (fp16 PyTorch is fine, max activation ~37), so fp32 is the default.
import copy, glob, sys

import cv2
import tensorrt as trt
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
import train
from check_warp import ms
from train import resize

PREC = sys.argv[1] if len(sys.argv) > 1 else "fp32"
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
H, W = 1088, 1920
TAG = f"{PREC}_s{SCALE}"
h, w = int(H * SCALE), int(W * SCALE)


class FlowOnly(torch.nn.Module):
    # the part TensorRT runs: downscale both frames + coarse-to-fine flow; fused_warp does the full-res rest.
    # fp32 in/out; inside runs in the net's dtype (TensorRT 11 is strongly typed: precision comes from the graph)
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.dtype = next(net.parameters()).dtype

    def forward(self, i0, i1):
        _, flow, mask = self.net.coarse_to_fine(resize(i0, SCALE).to(self.dtype), resize(i1, SCALE).to(self.dtype))
        return flow.float(), mask.float()


fused = load("fused_warp", ["fused_warp_ext.cpp", "fused_warp.cu"], extra_cuda_cflags=["-O3", "-ccbin", "/usr/bin/g++-13"])
net = train.Net().cuda().eval()
CKPT = sys.argv[3] if len(sys.argv) > 3 else "ckpt_game/best.pt"  # game fine-tune (2026-11-01), beat ckpt_hr on all 6 test clips
net.load_state_dict(torch.load(CKPT, map_location="cuda"))
model = FlowOnly(net).eval()  # fp32 reference
export = model if PREC == "fp32" else FlowOnly(copy.deepcopy(net).half()).eval()

x0, x1 = torch.zeros(1, 3, H, W, device="cuda"), torch.zeros(1, 3, H, W, device="cuda")
with torch.no_grad():
    torch.onnx.export(export, (x0, x1), f"flow_{TAG}.onnx", input_names=["i0", "i1"],
                      output_names=["flow", "mask"], opset_version=17, dynamo=False)

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
parser = trt.OnnxParser(network, logger)
if not parser.parse_from_file(f"flow_{TAG}.onnx"):
    raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
plan = builder.build_serialized_network(network, config)
open(f"flow_{TAG}.engine", "wb").write(plan)
print(f"built flow_{TAG}.engine ({plan.nbytes / 2**20:.1f} MiB)")

engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
ctx = engine.create_execution_context()
flow_t, mask_t = torch.empty(1, 4, h, w, device="cuda"), torch.empty(1, 1, h, w, device="cuda")
for name, t in (("i0", x0), ("i1", x1), ("flow", flow_t), ("mask", mask_t)):
    ctx.set_tensor_address(name, t.data_ptr())


def trt_frame():
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return fused.fused_warp(x0, x1, flow_t, mask_t)


def put(dst, frame):  # BGR uint8 1080p -> padded float in [0, 1]
    dst.copy_(F.pad(torch.from_numpy(frame).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, 8), mode="replicate"))


# correctness on real frames: every pair of every clip, outputs pre-filled with NaN so a read of
# uninitialised memory can't hide, flow compared with fp32 PyTorch
for clip in sorted(glob.glob("clips/*.mp4")):
    cap = cv2.VideoCapture(clip)
    put(x0, cap.read()[1])
    n = n_nan = n_off = 0
    worst = 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        put(x1, f)
        flow_t.fill_(float("nan"))
        mask_t.fill_(float("nan"))
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        with torch.no_grad():
            ref_flow, _ = model(x0, x1)
        n += 1
        if not (torch.isfinite(flow_t).all() and torch.isfinite(mask_t).all()):
            n_nan += 1
        else:
            d = (flow_t - ref_flow).abs().max().item()
            worst = max(worst, d)
            n_off += d > 1.0
        x0.copy_(x1)
    print(f"{clip}: {n} pairs, {n_nan} NaN, {n_off} off by >1 px, worst {worst:.3f} px (low-res) vs fp32 PyTorch")

print(f"TensorRT network only         {ms(lambda: ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)):.2f} ms")
print(f"TensorRT network + fused tail {ms(trt_frame):.2f} ms   ({TAG}, 1080p frame, {torch.cuda.get_device_name(0)})")
