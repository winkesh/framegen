# train.py: Stage 2 frame interpolation net (coarse-to-fine flow, RIFE/IFNet-style)
#   python train.py data/vimeo_triplet --chunk 1    # run 1 more epoch, resumes from ckpt/last.pt
#   python train.py data/vimeo_triplet --eval-only  # test PSNR of ckpt/best.pt
import argparse, math, os, random, time
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader, Dataset


FUSED = None  # set to the compiled fused_warp extension (see check_warp.py) to use it at inference


def warp(img, flow):
    # backward warp: out(x) = img(x + flow(x)), flow in pixels; samples in fp32, returns img's dtype
    dtype, img, flow = img.dtype, img.float(), flow.float()
    _, _, H, W = img.shape
    gy, gx = torch.meshgrid(torch.arange(H, device=img.device, dtype=torch.float32),
                            torch.arange(W, device=img.device, dtype=torch.float32), indexing="ij")
    x, y = gx + flow[:, 0], gy + flow[:, 1]
    grid = torch.stack((2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1), -1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True).to(dtype)


def resize(x, f):
    return x if f == 1 else F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False)


def conv(cin, cout, stride=1, act="prelu"):
    # act "leaky": TensorRT fuses it into the conv; a per-channel PReLU runs as its own step (19% of the engine's time)
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.PReLU(cout) if act == "prelu" else nn.LeakyReLU(0.1))


class Block(nn.Module):
    # works at 1/4 of its input res; predicts flow t->0, t->1 (4ch) + blend-mask logit (1ch)
    def __init__(self, cin, c, act="prelu", depth=6):
        super().__init__()
        self.down = nn.Sequential(conv(cin, c // 2, 2, act), conv(c // 2, c, 2, act))
        self.body = nn.Sequential(*[conv(c, c, 1, act) for _ in range(depth)])
        self.up = nn.ConvTranspose2d(c, 5, 4, 2, 1)

    def forward(self, x):
        h = self.down(x)
        h = self.body(h) + h
        return resize(self.up(h), 2)


class Net(nn.Module):
    # 3 blocks, coarse (1/4 res) to fine (full res); each refines the previous flow. H, W % 16 == 0.
    scales = (4, 2, 1)

    def __init__(self, width=1.0, act="prelu", depth=6):
        super().__init__()
        ch = lambda c: int(c * width) // 16 * 16
        # later blocks see i0, i1, both warped frames, current flow, current mask: 3+3+3+3+4+1
        self.blocks = nn.ModuleList([Block(6, ch(192), act, depth), Block(17, ch(128), act, depth), Block(17, ch(96), act, depth)])

    def forward(self, i0, i1, scale=1.0):
        # scale < 1: estimate flow on downscaled frames (cost ~ scale^2), then warp the full-res frames
        full0, full1 = i0, i1
        if scale != 1:
            i0, i1 = resize(i0, scale), resize(i1, scale)
        outs, flow, mask = self.coarse_to_fine(i0, i1)
        if scale != 1 and FUSED is not None and not torch.is_grad_enabled():
            # one-pass CUDA version of the branch below (fused_warp.cu), inference only
            f = lambda t: t.float().contiguous()
            outs.append(FUSED.fused_warp(f(full0), f(full1), f(flow), f(mask)))
        elif scale != 1:
            flow, mask = resize(flow, 1 / scale) / scale, resize(mask, 1 / scale)
            m = torch.sigmoid(mask.float())
            outs.append(m * warp(full0, flow[:, :2]) + (1 - m) * warp(full1, flow[:, 2:]))
        return outs  # prediction after each block; last is the final (full-res) one

    def coarse_to_fine(self, i0, i1):
        # -> per-block predictions, final flow (t->0, t->1) and blend-mask logit, all at the input's resolution
        outs, flow, mask = [], None, None
        for s, blk in zip(self.scales, self.blocks):
            x = torch.cat((i0, i1), 1) if flow is None else torch.cat((i0, i1, w0, w1, flow / s, mask), 1)
            d = resize(blk(resize(x, 1 / s)), s)
            df, dm = d[:, :4] * s, d[:, 4:5]
            flow = df if flow is None else flow + df
            mask = dm if mask is None else mask + dm
            w0, w1 = warp(i0, flow[:, :2]), warp(i1, flow[:, 2:])
            m = torch.sigmoid(mask.float())
            outs.append(m * w0 + (1 - m) * w1)
        return outs, flow, mask


def load_net(path, device="cuda"):
    # Net with the shape the checkpoint was trained at: width from block 0's first conv (ch(192) // 2 outputs),
    # activation from whether PReLU weights exist, depth from the number of body convs
    sd = torch.load(path, map_location=device)
    act = "prelu" if "blocks.0.down.0.1.weight" in sd else "leaky"
    depth = len({k.split(".")[3] for k in sd if k.startswith("blocks.0.body.")})
    net = Net(sd["blocks.0.down.0.0.weight"].shape[0] * 2 / 192, act, depth).to(device)
    net.load_state_dict(sd)
    return net


class Triplets(Dataset):
    def __init__(self, root, listfile, train):
        self.seq = Path(root) / "sequences"
        self.ids = (Path(root) / listfile).read_text().split()
        self.train = train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = self.seq / self.ids[i]
        im = np.stack([cv2.imread(str(d / f"im{k}.png")) for k in (1, 2, 3)])  # (3 frames, H, W, C)
        return to_triplet(augment(im, 256) if self.train else im)


def augment(im, crop):
    # im: (3 frames, H, W, C) uint8; random crop + flips + time reversal + channel swap
    H, W = im.shape[1:3]
    y, x = random.randint(0, H - crop), random.randint(0, W - crop)
    im = im[:, y:y + crop, x:x + crop]
    if random.random() < 0.5: im = im[:, :, ::-1]  # h-flip
    if random.random() < 0.5: im = im[:, ::-1]     # v-flip
    if random.random() < 0.5: im = im[::-1]        # play backwards
    if random.random() < 0.5: im = im[..., ::-1]   # BGR <-> RGB
    return im


def to_triplet(im):
    t = torch.from_numpy(np.ascontiguousarray(im)).permute(0, 3, 1, 2).float() / 255
    return t[0], t[1], t[2]


@torch.no_grad()
def evaluate(net, loader, dev):
    net.eval()
    scores = []
    for i0, gt, i1 in loader:
        i0, gt, i1 = i0.to(dev), gt.to(dev), i1.to(dev)
        pred = net(i0, i1)[-1]
        pred = (pred.clamp(0, 1) * 255).round() / 255  # quantize to 8-bit like the cv2.PSNR baselines
        scores.append(-10 * torch.log10(((pred - gt) ** 2).mean((1, 2, 3))))
    net.train()
    return torch.cat(scores).mean().item()


def selfcheck():
    img = torch.rand(1, 3, 32, 48)
    assert torch.allclose(warp(img, torch.zeros(1, 2, 32, 48)), img, atol=1e-5)
    shift = torch.zeros(1, 2, 32, 48)
    shift[:, 0] = 1  # sample 1px to the right
    assert torch.allclose(warp(img, shift)[..., :-1], img[..., 1:], atol=1e-5)
    net = Net()
    assert all(o.shape == img.shape for o in net(img, img))
    big = torch.rand(1, 3, 64, 128)  # 1/4 scale must still be a multiple of 16
    assert net(big, big, scale=0.25)[-1].shape == big.shape


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--chunk", type=int, default=1, help="epochs to run this invocation")
    p.add_argument("--total", type=int, default=100, help="epochs the cosine lr schedule spans")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--width", type=float, default=1.0, help="channel multiplier")
    p.add_argument("--act", default="prelu", choices=["prelu", "leaky"], help="leaky = fused by TensorRT, faster")
    p.add_argument("--depth", type=int, default=6, help="body convs per block")
    p.add_argument("--ckpt", default="ckpt", help="checkpoint dir")
    a = p.parse_args()
    selfcheck()

    dev = "cuda"
    os.makedirs(a.ckpt, exist_ok=True)
    net = Net(a.width, a.act, a.depth).to(dev)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    ep, best = 0, 0.0
    if os.path.exists(f"{a.ckpt}/last.pt"):
        c = torch.load(f"{a.ckpt}/last.pt", map_location=dev)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        ep, best = c["epoch"], c["best"]
        print(f"resumed at epoch {ep}, best {best:.2f} dB")
    test = DataLoader(Triplets(a.root, "tri_testlist.txt", False), 16, num_workers=4)
    if a.eval_only:
        net.load_state_dict(torch.load(f"{a.ckpt}/best.pt", map_location=dev))
        print(f"test PSNR {evaluate(net, test, dev):.2f} dB")
        return

    train = DataLoader(Triplets(a.root, "tri_trainlist.txt", True), a.bs, shuffle=True, drop_last=True,
                       num_workers=a.workers, pin_memory=True, persistent_workers=True)
    steps = a.total * len(train)
    print(f"params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M  "
          f"train {len(train.dataset)} triplets, {len(train)} steps/epoch")

    for _ in range(a.chunk):
        if ep >= a.total:
            break
        t0, tot = time.time(), torch.zeros((), device=dev)
        for it, (i0, gt, i1) in enumerate(train):
            step = ep * len(train) + it
            lr = 3e-6 + (a.lr - 3e-6) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / 500)  # short warmup
            i0, gt, i1 = (t.to(dev, non_blocking=True) for t in (i0, gt, i1))
            with torch.autocast("cuda", torch.bfloat16):
                outs = net(i0, i1)
            # supervise every block's prediction so the coarse ones learn too
            loss = sum(w * (o - gt).abs().mean() for w, o in zip((0.25, 0.5, 1.0), outs))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach()
        ep += 1
        psnr = evaluate(net, test, dev)
        # abort before saving: diverged (NaN) or not learning (worse than the 50/50 blend after an epoch)
        if not math.isfinite(psnr) or psnr < 25.61:
            raise SystemExit(f"ABORT epoch {ep}: test {psnr} dB (blend baseline 25.61), nothing saved")
        if psnr > best:
            best = psnr
            torch.save(net.state_dict(), f"{a.ckpt}/best.pt")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best}, f"{a.ckpt}/last.pt")
        print(f"epoch {ep}/{a.total}  loss {tot.item() / len(train):.4f}  test {psnr:.2f} dB  "
              f"best {best:.2f}  (DIS 33.36)  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
