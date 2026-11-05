# cut_check.py: does the app's scene cut rule (app/cut.h on thumbnails made from the 1/4-res net input) fire on the same
# frames as the reference, demo.py is_cut() on 1/16 thumbnails of the padded full frame? On EVERY consecutive pair of
# every clip (which have no cuts, so a fire there is a false alarm), then on the clips spliced into each other every
# second (real frames, a true cut at every splice, so the rule actually gets exercised).
# Build first (x64 Native Tools):  cl /nologo /O2 /EHsc /LD app\cut_check.cpp /Feout\cut_check.dll
#   py -3.12 cut_check.py
import ctypes, glob, os
from collections import deque
import cv2, numpy as np, torch
import torch.nn.functional as F
import train

H, SPLICE = 1088, 60
dll = ctypes.CDLL(os.path.abspath("out/cut_check.dll"))
dll.cut_create.restype = ctypes.c_void_p
dll.cut_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
dll.cut_destroy.argtypes = [ctypes.c_void_p]
CLIPS = sorted(glob.glob("clips/*.mp4"))


def hist(t):  # demo.py
    hsv = cv2.cvtColor((t[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_BGR2HSV)
    return cv2.normalize(cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]), None).flatten()


def as_ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def one_clip(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f, False


def spliced():  # SPLICE frames of each clip in turn; the first frame of each run is a cut, until the shortest clip ends
    caps = [cv2.VideoCapture(c) for c in CLIPS]
    k = 0
    while True:
        for i in range(SPLICE):
            ok, f = caps[k % len(caps)].read()
            if not ok:
                return
            yield f, i == 0 and k > 0
        k += 1


def check(name, frames):
    recent, app = deque(maxlen=30), dll.cut_create()
    prev = None
    n = r_n = a_n = b_n = cuts = r_hit = a_hit = 0
    only = []
    for f, is_cut in frames:
        t = torch.from_numpy(f).cuda().permute(2, 0, 1)[None].float() / 255
        t = F.pad(t, (0, 0, 0, H - t.shape[2]), mode="replicate")
        ref_t = F.avg_pool2d(t, 16)
        # the app's thumbnail: 4x4 average of the 1/4-res frame, planar B,G,R (gen.cu to_thumb)
        app_t = F.avg_pool2d(train.resize(t, 0.25), 4)[0].cpu().numpy().astype(np.float32).copy()
        if prev is not None:
            d = (ref_t - prev[0]).abs().mean().item() * 255
            med = float(np.median(recent)) if recent else d
            recent.append(d)
            ref = bool(d > 25 and d > 4 * med + 2 and cv2.compareHist(hist(prev[0]), hist(ref_t), cv2.HISTCMP_CORREL) < 0.5)
            a = bool(dll.cut_step(app, as_ptr(prev[1]), as_ptr(app_t)))
            n, r_n, a_n, b_n = n + 1, r_n + ref, a_n + a, b_n + (ref and a)
            cuts, r_hit, a_hit = cuts + is_cut, r_hit + (ref and is_cut), a_hit + (a and is_cut)
            if ref != a:
                only.append((n, "reference" if ref else "app", d))
        prev = (ref_t, app_t)
    dll.cut_destroy(app)
    print(f"{name}: {n} pairs, true cuts {cuts}; fired: reference {r_n} ({r_hit} on cuts), app {a_n} ({a_hit} on cuts), both {b_n}; "
          f"disagree on {len(only)}", flush=True)
    for k, who, d in only:
        print(f"     pair {k:5d}: {who} only (motion {d:.1f})")


for c in CLIPS:
    check(c, one_clip(c))
check("spliced clips", spliced())
