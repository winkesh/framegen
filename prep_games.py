# prep_games.py: game footage -> 1080p triplet PNGs for finetune.py
#   data/hr/game_train/<id>_<k>/im{1,2,3}.png   from data/yt_train/*/*  (training games, disjoint from every test game)
#   data/hr/game_val/<id>_<k>/im{1,2,3}.png     from 2 YouTube videos, used ONLY to pick the best checkpoint
# final scores come from aaa_eval.py on Minecraft / Elden Ring / Medal AAA, which neither split touches.
# triplet kept only if it has 3 distinct frames and no cut (same rule as aaa_eval.py); 4K/1440p -> 1080p (INTER_AREA)
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

OUT = "data/hr"
PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1]
TRAIN = sorted(p for p in glob.glob("data/yt_train/*/*") if p.endswith((".webm", ".mp4")))
VAL = ["data/yt/cyberpunk-2077/gHwJOepCZ6Y.webm", "data/yt/forza-horizon-5/3pGgPrbdKaU.webm"]
PER_VIDEO = {"game_train": 400, "game_val": 150}
small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def extract(job):
    path, split = job
    cap = cv2.VideoCapture(path)
    every = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // (PER_VIDEO[split] * 3))  # spread over the whole video
    vid, win, names, n, blend = os.path.basename(path).rsplit(".", 1)[0], [], [], 0, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        win.append(f if f.shape[0] <= 1080 else cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA))
        if len(win) < 3:
            continue
        a, g, b = win
        win = win[1:]
        n += 1
        if n % every or len(names) >= PER_VIDEO[split]:
            continue
        s = [small(x) for x in (a, g, b)]
        d0, d1 = np.abs(s[1] - s[0]).mean(), np.abs(s[2] - s[1]).mean()
        if min(d0, d1) < 0.3 or max(d0, d1) > 4 * min(d0, d1) + 5:
            continue
        name = f"{vid}_{n:06d}"
        os.makedirs(f"{OUT}/{split}/{name}", exist_ok=True)
        for j, x in enumerate((a, g, b), 1):
            cv2.imwrite(f"{OUT}/{split}/{name}/im{j}.png", x, PNG)
        names.append(name)
        blend.append(cv2.PSNR(cv2.addWeighted(a, 0.5, b, 0.5, 0), g))
    print(f"  {path}: {len(names)} triplets", flush=True)
    return split, names, blend


if __name__ == "__main__":
    assert not set(VAL) & set(TRAIN)
    jobs = [(p, "game_train") for p in TRAIN] + [(p, "game_val") for p in VAL]
    lists, blends = {"game_train": [], "game_val": []}, []
    with ProcessPoolExecutor(min(12, len(jobs))) as ex:
        for split, names, blend in ex.map(extract, jobs):
            lists[split] += names
            if split == "game_val":
                blends += blend
    for k, v in lists.items():
        open(f"{OUT}/{k}.txt", "w").write("\n".join(v) + "\n")
        print(f"{k}: {len(v)}")
    print(f"game_val blend baseline {np.mean(blends):.2f} dB  (pass as finetune.py --floor)")
