# aaa_scan.py: per clip -> resolution, fps, duration, hard cuts, duplicate-frame share (edit / fake-60 detector)
import glob, sys
from multiprocessing import Pool
import cv2, numpy as np

def scan(path):
    cap = cv2.VideoCapture(path)
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    prev, diffs = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            diffs.append(np.abs(g - prev).mean())
        prev = g
    d = np.array(diffs)
    # cut = big jump that is also >4x the local median motion (so fast camera pans don't count)
    med = np.array([np.median(d[max(0, i - 15):i + 16]) for i in range(len(d))])
    cuts = int(((d > 25) & (d > 4 * med + 2)).sum())
    dup = float((d < 0.3).mean()) if len(d) else 1.0
    return path, w, h, fps, len(d) + 1, cuts, dup

if __name__ == "__main__":
    with Pool(12) as p:
        for path, w, h, fps, n, cuts, dup in sorted(p.map(scan, sorted(p for p in glob.glob(sys.argv[1] + "/*/*") if p.endswith((".mp4", ".webm", ".mkv"))))):
            ok = h >= 900 and fps > 55 and cuts <= 1 and dup < 0.1
            print(f"{'KEEP' if ok else 'drop'} {path:60s} {w}x{h} {fps:5.1f}fps {n/fps:5.1f}s cuts={cuts:3d} dup={dup:.2f}")
