# rife.py: RIFE 4.25 IFNet (Practical-RIFE, MIT) re-written on our warp(), same module names so their flownet.pkl
# loads strictly. Interface matches train.Net: forward(i0, i1, scale) -> list, [-1] is the middle frame.
# scale = flow resolution (1, 0.5, 0.25), same meaning as RIFE's --scale; blocks run at 16/scale ... 1/scale.
import torch
import torch.nn as nn
import torch.nn.functional as F
from train import resize, warp


def conv(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p), nn.LeakyReLU(0.2, True))


class Head(nn.Module):  # per-frame feature encoder: 3 -> 4 channels, same resolution
    def __init__(self):
        super().__init__()
        self.cnn0, self.cnn1, self.cnn2 = nn.Conv2d(3, 16, 3, 2, 1), nn.Conv2d(16, 16, 3, 1, 1), nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.cnn3(self.relu(self.cnn2(self.relu(self.cnn1(self.relu(self.cnn0(x)))))))


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):  # -> flow delta (4), mask (1), hidden feat (8)
    def __init__(self, cin, c):
        super().__init__()
        self.conv0 = nn.Sequential(conv(cin, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow, scale):
        x = F.interpolate(x, scale_factor=1 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            x = torch.cat((x, F.interpolate(flow, scale_factor=1 / scale, mode="bilinear", align_corners=False) / scale), 1)
        t = self.lastconv(self.convblock(self.conv0(x)))
        t = F.interpolate(t, scale_factor=scale, mode="bilinear", align_corners=False)
        return t[:, :4] * scale, t[:, 4:5], t[:, 5:]


class Rife(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 8, 192)
        self.block1, self.block2 = IFBlock(8 + 4 + 8 + 8, 128), IFBlock(8 + 4 + 8 + 8, 96)
        self.block3, self.block4 = IFBlock(8 + 4 + 8 + 8, 64), IFBlock(8 + 4 + 8 + 8, 32)
        self.encode = Head()

    @classmethod
    def load(cls, path):
        net = cls()
        sd = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items() if "teacher" not in k and "caltime" not in k})
        return net

    def forward(self, i0, i1, scale=1.0, native=False):
        # native=True: RIFE's own --scale (blocks at 16/scale..1/scale, all warps at full res; slow, ~118 ms on a 3050)
        # native=False: our pipeline - shrink frames, run RIFE at its trained scale 1, upsample flow+mask, warp full res
        if scale != 1 and not native:
            full0, full1 = i0, i1
            _, flow, mask = self.coarse_to_fine(resize(i0, scale), resize(i1, scale), 1.0)
            flow, m = resize(flow, 1 / scale) / scale, torch.sigmoid(resize(mask, 1 / scale).float())
            return [m * warp(full0, flow[:, :2]) + (1 - m) * warp(full1, flow[:, 2:])]
        return [self.coarse_to_fine(i0, i1, scale)[0]]

    def coarse_to_fine(self, i0, i1, scale):  # -> (middle frame, flow, mask logit), all at the input's resolution
        H, W = i0.shape[2:]
        m = int(128 / scale)  # every block's stride-4 encoder at 16/scale needs this multiple (as RIFE's inference pads)
        pad = (0, -W % m, 0, -H % m)
        i0, i1 = F.pad(i0, pad, mode="replicate"), F.pad(i1, pad, mode="replicate")
        t = i0[:, :1] * 0 + 0.5
        f0, f1 = self.encode(i0), self.encode(i1)
        w0, w1, flow, mask, feat = i0, i1, None, None, None
        for blk, s in zip((self.block0, self.block1, self.block2, self.block3, self.block4), (16, 8, 4, 2, 1)):
            if flow is None:
                flow, mask, feat = blk(torch.cat((i0, i1, f0, f1, t), 1), None, s / scale)
            else:
                x = torch.cat((w0, w1, warp(f0, flow[:, :2]), warp(f1, flow[:, 2:]), t, mask, feat), 1)
                fd, mask, feat = blk(x, flow, s / scale)
                flow = flow + fd
            w0, w1 = warp(i0, flow[:, :2]), warp(i1, flow[:, 2:])
        m = torch.sigmoid(mask.float())
        return (m * w0 + (1 - m) * w1)[..., :H, :W], flow[..., :H, :W], mask[..., :H, :W]


if __name__ == "__main__":  # self-check: strict load + identity on equal frames + shapes at every scale
    import sys
    net = Rife.load(sys.argv[1]).cuda().eval()
    print(f"loaded strictly, {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params")
    x = torch.rand(1, 3, 1080, 1920, device="cuda")
    with torch.no_grad():
        for s in (1.0, 0.5, 0.25):
            y = net(x, x, s)[-1]
            assert y.shape == x.shape, y.shape
            print(f"scale {s}: same-frame error {(y - x).abs().max().item():.4f}")
