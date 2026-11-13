# finetune.py: Stage 2b, fine-tune ckpt/best.pt for big game motion in low-res-flow mode (X4K + Valorant)
#   python finetune.py --chunk 30   # resumes from ckpt_hr/last.pt; first run starts from ckpt/best.pt
import argparse, math, os, random, time
import cv2, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from train import Net, augment, resize, to_triplet

HR = "data/hr"
CROP = 768             # multiple of 64 so a 1/4-scale flow input stays a multiple of 16
GAPS = (1, 2, 4)       # X4K step between kept frames (8 ms each): outer frames 16 / 32 / 64 ms apart
SCALES = (0.25, 0.5)   # flow resolution; trained on both, 0.25 is the deployment target


class Train(Dataset):
    def __init__(self, games=False, cuts=0.0, same=0.0):
        read = lambda f: open(f"{HR}/{f}").read().split()
        self.items = [("x4k", n) for n in read("x4k.txt")] + [("val_train", n) for n in read("val_train.txt")]
        if games:  # AAA gameplay from prep_games.py
            self.items += [("game_train", n) for n in read("game_train.txt")]
        self.cuts, self.same = cuts, same
        # game / Valorant sequences are named <video>_<frame>: index them by video for same-game cuts
        self.video = {}
        for k, (split, name) in enumerate(self.items):
            if split != "x4k":
                v, f = name.rsplit("_", 1)
                self.video.setdefault((split, v), []).append((int(f), k))

    def __len__(self):
        return len(self.items)

    def paths(self, i):
        split, name = self.items[i]
        if split == "x4k":
            g = random.choice(GAPS)
            s = random.randint(0, 8 - 2 * g)
            return [f"{HR}/x4k/{name}/{s + k * g}.png" for k in range(3)]
        return [f"{HR}/{split}/{name}/im{k}.png" for k in (1, 2, 3)]

    def __getitem__(self, i):
        paths = self.paths(i)
        cut = random.random() < self.cuts
        if cut:
            # a scene cut: B from another sequence of the same split (same frame size; often the same game). There is no
            # real middle frame; the clean answer is the first frame unchanged, so the cut lands when the real B is shown.
            split, name = self.items[i]
            far = []
            if split != "x4k" and random.random() < self.same:  # same video, 240+ frames away: a cutscene-like cut
                v, f = name.rsplit("_", 1)
                far = [k for g, k in self.video[(split, v)] if abs(g - int(f)) >= 240]
            j = random.choice(far or [k for k in random.sample(range(len(self.items)), 20) if self.items[k][0] == split and k != i] or [i])
            paths = [paths[0], paths[0], self.paths(j)[2]]
        im = augment(np.stack([cv2.imread(p) for p in paths]), CROP)
        if cut:  # augment may play it backwards: the target is always the first input frame, after augmentation
            im = im[[0, 0, 2]]
        return to_triplet(im)


class CutTest(Dataset):
    """held-out cuts: frame A of one test sequence, B of another; the clean answer is A"""

    def __init__(self, split="game_val"):
        self.split = split
        self.names = open(f"{HR}/{split}.txt").read().split()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        other = self.names[(i + len(self.names) // 2) % len(self.names)]
        a = cv2.imread(f"{HR}/{self.split}/{self.names[i]}/im1.png")
        return to_triplet(np.stack([a, a, cv2.imread(f"{HR}/{self.split}/{other}/im3.png")]))


class Test(Dataset):
    def __init__(self, split="val_test"):
        self.split = split
        self.names = open(f"{HR}/{split}.txt").read().split()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return to_triplet(np.stack([cv2.imread(f"{HR}/{self.split}/{self.names[i]}/im{k}.png") for k in (1, 2, 3)]))


@torch.no_grad()
def evaluate(net, loader):
    net.eval()
    scores = {s: [] for s in SCALES}
    for i0, gt, i1 in loader:
        # pad 1080 -> 1088 so every flow scale stays a multiple of 16
        i0, gt, i1 = (F.pad(t.cuda(), (0, 0, 0, 8), mode="replicate") for t in (i0, gt, i1))
        for s in SCALES:
            with torch.autocast("cuda", torch.float16):
                p = net(i0, i1, s)[-1]
            p = (p.float().clamp(0, 1) * 255).round() / 255
            scores[s].append(-10 * torch.log10(((p - gt)[..., :1080, :] ** 2).mean((1, 2, 3))))
    net.train()
    return {s: torch.cat(v).mean().item() for s, v in scores.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", type=int, default=30, help="epochs to run this invocation")
    p.add_argument("--total", type=int, default=30, help="epochs the cosine lr schedule spans")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--width", type=float, default=1.0, help="channel multiplier, must match --init")
    p.add_argument("--act", default="prelu", choices=["prelu", "leaky"], help="must match --init")
    p.add_argument("--depth", type=int, default=6, help="body convs per block, must match --init")
    p.add_argument("--init", default="ckpt/best.pt", help="starting weights, or none")
    p.add_argument("--out", default="ckpt_hr", help="checkpoint dir")
    p.add_argument("--games", action="store_true", help="also train on data/hr/game_train (prep_games.py)")
    p.add_argument("--test", default="val_test", help="split that picks best.pt: val_test (Valorant) or game_val")
    p.add_argument("--floor", type=float, default=24.63, help="abort if test@0.25 drops below this (the split's blend)")
    p.add_argument("--cuts", type=float, default=0.0, help="share of training samples that are scene cuts (target: frame A)")
    p.add_argument("--same", type=float, default=0.0, help="share of cuts taken from the same video, 240+ frames away")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    net = Net(a.width, a.act, a.depth).cuda()
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    ep, best = 0, 0.0
    test = DataLoader(Test(a.test), 4, num_workers=6)
    cut_test = DataLoader(CutTest(a.test), 4, num_workers=6) if a.cuts else None
    cut_score = lambda: f"  cuts vs clean A@0.25 {evaluate(net, cut_test)[0.25]:.2f} dB" if cut_test else ""
    if os.path.exists(f"{a.out}/last.pt"):
        c = torch.load(f"{a.out}/last.pt", map_location="cuda")
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        ep, best = c["epoch"], c["best"]
        print(f"resumed at epoch {ep}, best {best:.2f} dB")
    else:
        if a.init != "none":  # "none" = train from scratch
            net.load_state_dict(torch.load(a.init, map_location="cuda"))
        r = evaluate(net, test)
        print(f"epoch 0 (init {a.init})  test@0.25 {r[0.25]:.2f}  test@0.5 {r[0.5]:.2f} dB{cut_score()}", flush=True)

    train = DataLoader(Train(a.games, a.cuts, a.same), a.bs, shuffle=True, drop_last=True, num_workers=a.workers,
                       pin_memory=True, persistent_workers=True)
    steps = a.total * len(train)
    print(f"train {len(train.dataset)} triplets, {len(train)} steps/epoch, {len(test.dataset)} test triplets")

    for _ in range(a.chunk):
        if ep >= a.total:
            break
        t0, tot = time.time(), torch.zeros((), device="cuda")
        for it, (i0, gt, i1) in enumerate(train):
            step = ep * len(train) + it
            lr = 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / 200)
            i0, gt, i1 = (t.cuda(non_blocking=True) for t in (i0, gt, i1))
            s = random.choice(SCALES)
            with torch.autocast("cuda", torch.bfloat16):
                outs = net(i0, i1, s)
            # full-res output is what matters; the low-res per-block outputs get lighter supervision
            gl = resize(gt, s)
            loss = (outs[-1] - gt).abs().mean() + sum(w * (o - gl).abs().mean() for w, o in zip((0.1, 0.2, 0.4), outs[:3]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach()
        ep += 1
        r = evaluate(net, test)
        # abort before saving: diverged (NaN) or worse than the 50/50 blend on the held-out clips
        if not all(map(math.isfinite, r.values())) or r[0.25] < a.floor:
            raise SystemExit(f"ABORT epoch {ep}: test {r} dB (blend baseline {a.floor}), nothing saved")
        if r[0.25] > best:
            best = r[0.25]
            torch.save(net.state_dict(), f"{a.out}/best.pt")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best}, f"{a.out}/last.pt")
        print(f"epoch {ep}/{a.total}  loss {tot.item() / len(train):.4f}  test@0.25 {r[0.25]:.2f}  "
              f"test@0.5 {r[0.5]:.2f} dB  best@0.25 {best:.2f}{cut_score()}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
