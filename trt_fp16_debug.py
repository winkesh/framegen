# trt_fp16_debug.py: find what breaks the fp16 TensorRT engine (NaN / wrong flow on real frames, fp16 PyTorch is fine)
#   PATH=~/.venvs/framegen/bin:$PATH ~/.venvs/framegen/bin/python trt_fp16_debug.py
# builds fp16 engines for prefixes of the network (blocks 0..k) and with TensorRT tactic sources switched off,
# checks each on 100 real frame pairs vs fp32 PyTorch of the same prefix, outputs pre-filled with NaN.
import copy, glob, sys
import cv2, tensorrt as trt, torch
import torch.nn.functional as F
import train
from train import resize, warp

SCALE, H, W = 0.25, 1088, 1920
LOG = trt.Logger(trt.Logger.ERROR)


class Prefix(torch.nn.Module):  # train.Net.coarse_to_fine limited to the first k blocks -> (flow, mask) after block k-1
    def __init__(self, net, k):
        super().__init__()
        self.net, self.k = net, k
        self.dtype = next(net.parameters()).dtype

    def forward(self, i0, i1):
        i0, i1 = resize(i0, SCALE).to(self.dtype), resize(i1, SCALE).to(self.dtype)
        flow = mask = None
        for s, blk in list(zip(self.net.scales, self.net.blocks))[:self.k]:
            x = torch.cat((i0, i1), 1) if flow is None else torch.cat((i0, i1, w0, w1, flow / s, mask), 1)
            d = resize(blk(resize(x, 1 / s)), s)
            df, dm = d[:, :4] * s, d[:, 4:5]
            flow = df if flow is None else flow + df
            mask = dm if mask is None else mask + dm
            w0, w1 = warp(i0, flow[:, :2]), warp(i1, flow[:, 2:])
        return flow.float(), mask.float()


def build(model, tactics=None, weak_fp16=False):
    # weak_fp16: fp32 graph + BuilderFlag.FP16, TensorRT picks precision per layer (TensorRT 10 only; 11 removed it)
    x = torch.zeros(1, 3, H, W, device="cuda")
    with torch.no_grad():
        torch.onnx.export(model, (x, x), "dbg.onnx", input_names=["i0", "i1"], output_names=["flow", "mask"],
                          opset_version=17, dynamo=False)
    b = trt.Builder(LOG)
    net = b.create_network(0 if weak_fp16 else 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    trt.OnnxParser(net, LOG).parse_from_file("dbg.onnx")
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if weak_fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    if tactics is not None:
        cfg.set_tactic_sources(tactics)
    return trt.Runtime(LOG).deserialize_cuda_engine(b.build_serialized_network(net, cfg))


def frames(n=100):
    cap = cv2.VideoCapture(sorted(glob.glob("clips/*.mp4"))[0])
    fs = []
    while len(fs) < 2 * n:
        ok, f = cap.read()
        if not ok:
            break
        fs.append(f)
    put = lambda f: F.pad(torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255, (0, 0, 0, 8), mode="replicate")
    return [(put(fs[i]), put(fs[i + 1])) for i in range(0, len(fs) - 1, 2)]


class Probe(torch.nn.Module):  # full coarse-to-fine with a different way of building block 2's input
    # mode "x": output block 2's input itself (17 ch) instead of flow; "pad8": zero-pad it to 24 ch (+ zero weights);
    # "cat32": build it with an fp32 concat, then cast to fp16
    def __init__(self, net, mode):
        super().__init__()
        self.net, self.mode = net, mode
        self.dtype = next(net.parameters()).dtype
        if mode == "pad8":
            c0 = net.blocks[2].down[0][0]
            w = torch.zeros(c0.out_channels, 24, 3, 3, dtype=c0.weight.dtype, device=c0.weight.device)
            w[:, :17] = c0.weight.data
            c0.weight = torch.nn.Parameter(w)
            c0.in_channels = 24

    def forward(self, i0, i1):
        i0, i1 = resize(i0, SCALE).to(self.dtype), resize(i1, SCALE).to(self.dtype)
        flow = mask = None
        for k, (s, blk) in enumerate(zip(self.net.scales, self.net.blocks)):
            if flow is None:
                x = torch.cat((i0, i1), 1)
            elif k == 2 and self.mode == "cat32":
                x = torch.cat([t.float() for t in (i0, i1, w0, w1, flow / s, mask)], 1).to(self.dtype)
            else:
                x = torch.cat((i0, i1, w0, w1, flow / s, mask), 1)
            if k == 2 and self.mode == "x":
                return x.float(), mask.float()
            if k == 2 and self.mode == "pad8":
                x = torch.cat((x, torch.zeros_like(x[:, :7])), 1)
            d = resize(blk(resize(x, 1 / s)), s)
            df, dm = d[:, :4] * s, d[:, 4:5]
            flow = df if flow is None else flow + df
            mask = dm if mask is None else mask + dm
            w0, w1 = warp(i0, flow[:, :2]), warp(i1, flow[:, 2:])
        return flow.float(), mask.float()


def check(name, engine, ref, pairs):
    ctx = engine.create_execution_context()
    x0, x1 = torch.empty(1, 3, H, W, device="cuda"), torch.empty(1, 3, H, W, device="cuda")
    fl, mk = (torch.empty(tuple(engine.get_tensor_shape(n)), device="cuda") for n in ("flow", "mask"))
    for n, t in (("i0", x0), ("i1", x1), ("flow", fl), ("mask", mk)):
        ctx.set_tensor_address(n, t.data_ptr())
    nan = off = 0
    worst = 0.0
    for a, b in pairs:
        x0.copy_(a), x1.copy_(b), fl.fill_(float("nan")), mk.fill_(float("nan"))
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        with torch.no_grad():
            rf, _ = ref(a, b)
        torch.cuda.synchronize()
        if not (torch.isfinite(fl).all() and torch.isfinite(mk).all()):
            nan += 1
            continue
        d = (fl - rf).abs().max().item()
        worst, off = max(worst, d), off + (d > 1)
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(10):
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    ev0.record()
    for _ in range(50):
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    ev1.record()
    torch.cuda.synchronize()
    print(f"{name:42s} NaN {nan:3d}/{len(pairs)}  >1px {off:3d}  worst {worst:8.3f} px  {ev0.elapsed_time(ev1) / 50:.2f} ms",
          flush=True)


class F32(torch.nn.Module):  # run a sub-module in fp32 inside the fp16 net (strongly typed: explicit casts)
    def __init__(self, m):
        super().__init__()
        self.m = m.float()

    def forward(self, x):
        return self.m(x.float()).half()


def mixed(net32, part):  # fp16 net with block 2's <part> (down / body / up / all) kept in fp32
    n = copy.deepcopy(net32).half()
    blk = n.blocks[2]
    if part == "all":
        n.blocks[2] = F32(copy.deepcopy(net32.blocks[2]))
    else:
        setattr(blk, part, F32(copy.deepcopy(getattr(net32.blocks[2], part))))
    return n


if __name__ == "__main__":
    net32 = train.Net().cuda().eval()
    net32.load_state_dict(torch.load("ckpt_game/best.pt", map_location="cuda"))
    net16 = copy.deepcopy(net32).half()
    pairs = frames()
    full32 = Prefix(net32, 3).eval()
    if sys.argv[1:] == ["version"]:  # same tests on whichever TensorRT is importable (PYTHONPATH=~/.venvs/trt10)
        print("TensorRT", trt.__version__)
        check("fp16 strongly typed (fp16 graph)", build(Prefix(net16, 3).eval()), full32, pairs)
        if hasattr(trt.BuilderFlag, "FP16"):
            check("fp16 weakly typed (fp32 graph + FP16 flag)", build(full32, weak_fp16=True), full32, pairs)
        check("fp32 (control)", build(full32), full32, pairs)
        sys.exit()
    if sys.argv[1:] == ["input"]:  # is block 2's input already corrupted? and do pad8 / fp32-concat fix it?
        check("fp16, block 2 INPUT vs fp32 (diff in px/value)", build(Probe(net16, "x").eval()), Probe(net32, "x").eval(), pairs)
        check("fp16, block 2 input zero-padded to 24 ch",
              build(Probe(copy.deepcopy(net16), "pad8").eval()), full32, pairs)
        check("fp16, block 2 input concat in fp32", build(Probe(net16, "cat32").eval()), full32, pairs)
        sys.exit()
    if sys.argv[1:] == ["parts"]:  # bisect inside block 2
        for part in ("all", "down", "body", "up"):
            check(f"fp16, block 2 {part} in fp32", build(Prefix(mixed(net32, part), 3).eval()), full32, pairs)
        sys.exit()
    for k in (1, 2, 3):
        check(f"fp16 blocks 0..{k - 1}", build(Prefix(net16, k).eval()), Prefix(net32, k).eval(), pairs)
    full16, full32 = Prefix(net16, 3).eval(), Prefix(net32, 3).eval()
    check("fp16 full, no cuBLAS/cuDNN/edge-mask/JIT", build(full16, 0), full32, pairs)
    check("fp32 full (control)", build(full32), full32, pairs)
