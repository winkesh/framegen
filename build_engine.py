# build_engine.py: an fp16 TensorRT engine from an export_onnx.py ONNX, the same way trtexec --fp16 builds the app's
# engines (weakly typed fp32 ONNX + FP16 flag, TensorRT 10), for machines without trtexec (idi). An engine only runs on
# the GPU it was built for, so on idi this is for checking a model's fp16 precision, not for the app.
#   python build_engine.py <in.onnx> <out.engine>
import sys
import tensorrt as trt

LOG = trt.Logger(trt.Logger.WARNING)
b = trt.Builder(LOG)
network = b.create_network(0)
if not trt.OnnxParser(network, LOG).parse_from_file(sys.argv[1]):
    raise SystemExit(f"ONNX parse failed: {sys.argv[1]}")
cfg = b.create_builder_config()
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
cfg.set_flag(trt.BuilderFlag.FP16)
plan = b.build_serialized_network(network, cfg)
if plan is None:
    raise SystemExit("engine build failed")
open(sys.argv[2], "wb").write(plan)
print(f"{sys.argv[2]}: {plan.nbytes / 1e6:.1f} MB, TensorRT {trt.__version__}")
