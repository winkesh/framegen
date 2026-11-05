# int8_build.py: an INT8 (+fp16 fallback) TensorRT engine from an export_onnx.py ONNX (1/4-res frames in), calibrated
# on real frame pairs prepared exactly like the app feeds the net (pad to 1088 rows, bilinear 1/4 downscale).
# Calibration uses every 10th pair of the first 2000 frames of one clip (default cyberpunk), so judge the result with
# trt_verify.py mainly on the OTHER clips. Windows: run with C:\TensorRT\bin on PATH, AC power (tactics are timed).
#   py -3.12 int8_build.py flow_fp32_s0.25_in4.onnx flow_int8_s0.25_in4.engine [clips/cyberpunk.mp4]
import os, sys
os.add_dll_directory(r"C:\TensorRT\bin")
import cv2, tensorrt as trt, torch
import torch.nn.functional as F
import train

ONNX, ENGINE = sys.argv[1], sys.argv[2]
CLIP = sys.argv[3] if len(sys.argv) > 3 else "clips/cyberpunk.mp4"
H, SCALE = 1088, 0.25
LOG = trt.Logger(trt.Logger.WARNING)


def pairs():  # (i0, i1) on the GPU, 1x3x272x480 each
    cap, prev, n = cv2.VideoCapture(CLIP), None, 0
    while n < 2000:
        ok, f = cap.read()
        if not ok:
            return
        t = torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255
        t = train.resize(F.pad(t, (0, 0, 0, H - t.shape[2]), mode="replicate"), SCALE).contiguous()
        if prev is not None and n % 10 == 0:
            yield prev, t
        prev, n = t, n + 1


class Calib(trt.IInt8EntropyCalibrator2):
    def __init__(self):
        super().__init__()
        self.it, self.keep = pairs(), None
        self.cache = ENGINE + ".calib"

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        try:
            self.keep = dict(zip(("i0", "i1"), next(self.it)))
        except StopIteration:
            return None
        return [self.keep[n].data_ptr() for n in names]

    def read_calibration_cache(self):
        return open(self.cache, "rb").read() if os.path.exists(self.cache) else None

    def write_calibration_cache(self, cache):
        open(self.cache, "wb").write(cache)


b = trt.Builder(LOG)
network = b.create_network(0)
if not trt.OnnxParser(network, LOG).parse_from_file(ONNX):
    raise SystemExit(f"ONNX parse failed: {ONNX}")
cfg = b.create_builder_config()
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
cfg.set_flag(trt.BuilderFlag.FP16)
cfg.set_flag(trt.BuilderFlag.INT8)
cfg.int8_calibrator = Calib()
plan = b.build_serialized_network(network, cfg)
if plan is None:
    raise SystemExit("engine build failed")
open(ENGINE, "wb").write(plan)
print(f"{ENGINE}: {plan.nbytes / 1e6:.1f} MB (INT8 + fp16, calibrated on {CLIP})")
