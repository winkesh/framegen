# export_onnx.py: the flow network of a checkpoint (any width) as fp32 ONNX for the Windows app: two frames already
# downscaled to 1/4 res (272x480, i.e. F.interpolate(pad(x), 0.25, bilinear) of the 1088x1920 padded frame; the app does
# that downscale itself) in, 1/4-res flow (4ch) + mask (1ch) out. Build the engine from it with
#   trtexec --onnx=<out.onnx> --saveEngine=<out.engine> --fp16      (weakly typed fp16, TensorRT 10)
#   py -3.12 export_onnx.py ckpt_game/best.pt flow_fp32_s0.25_in4.onnx
import sys
import torch
import train

H, W, SCALE = 1088, 1920, 0.25


class FlowOnly(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, i0, i1):
        _, flow, mask = self.net.coarse_to_fine(i0, i1)
        return flow, mask


net = train.load_net(sys.argv[1], "cpu").eval()
x = torch.zeros(1, 3, int(H * SCALE), int(W * SCALE))
with torch.no_grad():
    torch.onnx.export(FlowOnly(net), (x, x), sys.argv[2], input_names=["i0", "i1"], output_names=["flow", "mask"],
                      opset_version=17, dynamo=False)
print(f"{sys.argv[2]}: width {net.blocks[0].down[0][0].out_channels * 2 / 192}, "
      f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params")
