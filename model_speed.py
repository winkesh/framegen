# model_speed.py: how fast would a smaller flow net be on THIS GPU? Speed doesn't depend on the weights, so each
# candidate is exported with random init and built like the real engine (fp32 ONNX + FP16 flag, weakly typed,
# TensorRT 10), then timed: median of 500 enqueues after 200 warm-up, CUDA events. Run with nothing else on the GPU.
#   python model_speed.py [width ...]      (default 1.0 0.75 0.5; flow at 1/4, 1088x1920 frames)
import statistics, sys
import tensorrt as trt
import torch
import train
from train import resize

H, W, SCALE = 1088, 1920, 0.25
LOG = trt.Logger(trt.Logger.ERROR)


class FlowOnly(torch.nn.Module):  # same graph as trt_build.py's: shrink both frames, coarse-to-fine flow + mask
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, i0, i1):
        _, flow, mask = self.net.coarse_to_fine(resize(i0, SCALE), resize(i1, SCALE))
        return flow, mask


def time_engine(plan):
    engine = trt.Runtime(LOG).deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    buffers = []  # keeps the io tensors alive while timing
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        buffers.append(torch.rand(tuple(engine.get_tensor_shape(name)), device="cuda"))
        ctx.set_tensor_address(name, buffers[-1].data_ptr())
    stream = torch.cuda.Stream()
    times = []
    with torch.cuda.stream(stream):
        for k in range(700):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            ctx.execute_async_v3(stream.cuda_stream)
            e.record()
            e.synchronize()
            if k >= 200:
                times.append(s.elapsed_time(e))
    return statistics.median(times)


print(f"{torch.cuda.get_device_name(0)}, TensorRT {trt.__version__}, flow 1/{round(1 / SCALE)}, {H}x{W}")
for width in map(float, sys.argv[1:] or ["1.0", "0.75", "0.5"]):
    net = train.Net(width).eval()
    x = torch.zeros(1, 3, H, W)
    onnx = f"speed_w{width}.onnx"
    with torch.no_grad():
        torch.onnx.export(FlowOnly(net), (x, x), onnx, input_names=["i0", "i1"], output_names=["flow", "mask"],
                          opset_version=17, dynamo=False)
    b = trt.Builder(LOG)
    network = b.create_network(0)
    if not trt.OnnxParser(network, LOG).parse_from_file(onnx):
        raise SystemExit(f"ONNX parse failed for width {width}")
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    ms = time_engine(b.build_serialized_network(network, cfg))
    print(f"width {width:4}  {sum(p.numel() for p in net.parameters()) / 1e6:5.2f}M params  {ms:.3f} ms", flush=True)
