# cut_probe.py: per frame pair, motion diff (current rule) vs colour-histogram correlation, on a no-cut and a cut-heavy clip
import sys, cv2, numpy as np

def stats(path, limit):
    cap, prev, rows = cv2.VideoCapture(path), None, []
    while len(rows) < limit:
        ok, f = cap.read()
        if not ok:
            break
        t = cv2.resize(f, (120, 68), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        h = cv2.normalize(h, None).flatten()
        g = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            rows.append((np.abs(g - prev[1]).mean(), cv2.compareHist(prev[0], h, cv2.HISTCMP_CORREL)))
        prev = (h, g)
    return np.array(rows)

for path, limit in ((sys.argv[1], 30000), (sys.argv[2], 10**9)):
    r = stats(path, limit)
    d, c = r[:, 0], r[:, 1]
    med = np.array([np.median(d[max(0, i - 30):i]) if i else d[0] for i in range(len(d))])
    motion_rule = (d > 25) & (d > 4 * med + 2)
    print(f"{path}: {len(d)} pairs | motion rule fires {motion_rule.sum()}"
          + "".join(f" | hist corr <{t}: {(c < t).sum()}" for t in (0.3, 0.5, 0.7))
          + f" | both(motion & corr<0.5): {(motion_rule & (c < 0.5)).sum()}")
