# model_speed.py: how fast would a different flow net be on THIS GPU? Speed doesn't depend on the weights, so each
# candidate is exported with random init in the app's form (1/4-res frames in, like export_onnx.py) and built like the
# real engine (fp32 ONNX + FP16 flag, weakly typed, TensorRT 10), then timed: median of 500 enqueues after 200
# warm-up, CUDA events. Run with nothing else on the GPU, on AC power.
#   python model_speed.py [width[:act[:depth]] ...]   act prelu (current) or leaky; depth = body convs per block (6)
#   e.g.  python model_speed.py 1.0 1.0:leaky 0.75:leaky:4
import os, statistics, sys
os.add_dll_directory(r"C:\TensorRT\bin")
import tensorrt as trt
import torch
import train

H, W = 1088 // 4, 1920 // 4
LOG = trt.Logger(trt.Logger.ERROR)


class FlowOnly(torch.nn.Module):  # export_onnx.py's graph
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, i0, i1):
        _, flow, mask = self.net.coarse_to_fine(i0, i1)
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


print(f"{torch.cuda.get_device_name(0)}, TensorRT {trt.__version__}, 1/4-res input {H}x{W}")
for spec in sys.argv[1:] or ["1.0", "0.75", "0.5"]:
    parts = spec.split(":")
    width, act, depth = float(parts[0]), parts[1] if len(parts) > 1 else "prelu", int(parts[2]) if len(parts) > 2 else 6
    net = train.Net(width, act, depth).eval()
    x = torch.zeros(1, 3, H, W)
    onnx = f"out/speed_{spec.replace(':', '_')}.onnx"
    with torch.no_grad():
        torch.onnx.export(FlowOnly(net), (x, x), onnx, input_names=["i0", "i1"], output_names=["flow", "mask"],
                          opset_version=17, dynamo=False)
    b = trt.Builder(LOG)
    network = b.create_network(0)
    if not trt.OnnxParser(network, LOG).parse_from_file(onnx):
        raise SystemExit(f"ONNX parse failed for {spec}")
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    ms = time_engine(b.build_serialized_network(network, cfg))
    print(f"{spec:16}  {sum(p.numel() for p in net.parameters()) / 1e6:5.2f}M params  {ms:.3f} ms", flush=True)
