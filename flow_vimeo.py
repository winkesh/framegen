# flow_vimeo.py: python flow_vimeo.py vimeo_triplet
import sys, cv2, numpy as np
from pathlib import Path

root = Path(sys.argv[1])
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

def warp(img, flow):
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

scores = []
for line in (root / "tri_testlist.txt").read_text().split():
    d = root / "sequences" / line
    a, gt, b = (cv2.imread(str(d / f"im{i}.png")) for i in (1, 2, 3))
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    f01, f10 = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    # linear-motion approx of flow from the middle frame (Super SloMo, t=0.5)
    ft0 = -0.25 * f01 + 0.25 * f10
    ft1 = 0.25 * f01 - 0.25 * f10
    pred = cv2.addWeighted(warp(a, ft0), 0.5, warp(b, ft1), 0.5, 0)
    scores.append(cv2.PSNR(pred, gt))

print(f"DIS warp: {np.mean(scores):.2f} dB   (blend baseline 25.61)")
s = np.array(scores)
print(f"median {np.median(s):.2f}  p10 {np.percentile(s,10):.2f}  p90 {np.percentile(s,90):.2f}  worse-than-blend-avg {(s<25.61).mean()*100:.1f}%")
