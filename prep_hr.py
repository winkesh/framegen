# prep_hr.py: python prep_hr.py  -- extract high-res frames from X4K + Valorant into data/hr, print test baselines
#   data/hr/x4k/<clip>/{0..8}.png       every 8th frame of the 65 @1000fps (8 ms apart)
#   data/hr/val_train/<name>/im{1,2,3}.png  every 4th clean triplet of the training clips
#   data/hr/val_test/<name>/im{1,2,3}.png   every 5th clean triplet of 5 whole held-out clips
import glob, os, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor

OUT = "data/hr"
PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1]  # bigger files, much faster to write/read
VAL = sorted(glob.glob("data/valorant/*.mp4"))
VAL_TEST = VAL[::4][:5]  # whole clips held out, never trained on
VAL_TRAIN = [v for v in VAL if v not in VAL_TEST]


def x4k(p):
    name = p.split("/")[-2] + "_" + os.path.basename(p)[:-4]
    d = f"{OUT}/x4k/{name}"
    os.makedirs(d, exist_ok=True)
    cap, i = cv2.VideoCapture(p), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % 8 == 0:
            cv2.imwrite(f"{d}/{i // 8}.png", f, PNG)
        i += 1
    return name if i == 65 else None


def clean_triplets(p):
    cap, win = cv2.VideoCapture(p), []
    while True:
        ok, f = cap.read()
        if not ok:
            return
        win.append(f)
        if len(win) == 3:
            a, g, b = win
            win = win[2:]
            if not (np.array_equal(a, g) or np.array_equal(g, b)):
                yield a, g, b


def valorant(job):
    p, split, every = job
    base, names = os.path.basename(p)[:-4], []
    for k, tri in enumerate(clean_triplets(p)):
        if k % every:
            continue
        name = f"{base}_{k:05d}"
        os.makedirs(f"{OUT}/{split}/{name}", exist_ok=True)
        for j, f in enumerate(tri, 1):
            cv2.imwrite(f"{OUT}/{split}/{name}/im{j}.png", f, PNG)
        names.append(name)
    return names


def baselines(name):  # blend + DIS (Stage 1 method) on one test triplet
    a, gt, b = (cv2.imread(f"{OUT}/val_test/{name}/im{j}.png") for j in (1, 2, 3))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = a.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warp = lambda img, fl: cv2.remap(img, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    f01, f10 = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    pred = cv2.addWeighted(warp(a, -0.25 * f01 + 0.25 * f10), 0.5, warp(b, 0.25 * f01 - 0.25 * f10), 0.5, 0)
    return cv2.PSNR(cv2.addWeighted(a, 0.5, b, 0.5, 0), gt), cv2.PSNR(pred, gt)


if __name__ == "__main__":
    jobs = [(p, "val_train", 4) for p in VAL_TRAIN] + [(p, "val_test", 5) for p in VAL_TEST]
    with ProcessPoolExecutor(12) as ex:
        xs = [n for n in ex.map(x4k, sorted(glob.glob("data/x4k/encoded_train/*/*.mp4")), chunksize=16) if n]
        res = list(ex.map(valorant, jobs))
        lists = {"x4k": xs, "val_train": [], "val_test": []}
        for (_, split, _), names in zip(jobs, res):
            lists[split] += names
        for k, v in lists.items():
            open(f"{OUT}/{k}.txt", "w").write("\n".join(v) + "\n")
            print(f"{k}: {len(v)}")
        print("held-out clips:", [os.path.basename(p) for p in VAL_TEST])
        s = np.array(list(ex.map(baselines, lists["val_test"], chunksize=4)))
        print(f"val_test baselines: blend {s[:, 0].mean():.2f} dB   DIS {s[:, 1].mean():.2f} dB")
