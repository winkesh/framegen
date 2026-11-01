# baseline_vimeo.py: python baseline_vimeo.py vimeo_triplet
import sys, cv2, numpy as np
from pathlib import Path

root = Path(sys.argv[1])
rep, blend = [], []
for line in (root / "tri_testlist.txt").read_text().split():
    d = root / "sequences" / line
    a, gt, b = (cv2.imread(str(d / f"im{i}.png")) for i in (1, 2, 3))
    rep.append(cv2.PSNR(a, gt))
    blend.append(cv2.PSNR(cv2.addWeighted(a, 0.5, b, 0.5, 0), gt))

print(f"triplets={len(rep)}")
print(f"repeat: {np.mean(rep):.2f} dB   blend: {np.mean(blend):.2f} dB")
print(f"inf (identical) repeat={np.isinf(rep).sum()} blend={np.isinf(blend).sum()}")
