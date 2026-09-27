#!/usr/bin/env python3
"""
Barrido de --max-disp sobre el mismo ground truth VR180 (pileta, reposeras en
primer plano). La profundidad se calcula UNA sola vez por frame (no depende de
max_disp); solo se repite make_stereo (barato) para cada valor del barrido.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, ".")
from stereo3d import DepthEstimator, DepthNormalizer, make_stereo

BASE = Path(__file__).parent
FRAMES_L = BASE / "frames_L"
FRAMES_R = BASE / "frames_R"

CONVERGENCE = 0.4
BLUR_FRAC = 0.006
MAX_DISP_FRACS = [0.022, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.13]


def main():
    l_paths = sorted(FRAMES_L.glob("*.png"))
    r_paths = sorted(FRAMES_R.glob("*.png"))
    assert len(l_paths) == len(r_paths)
    print(f"{len(l_paths)} pares de frames")

    w = cv2.imread(str(l_paths[0])).shape[1]
    blur = BLUR_FRAC * w

    depth = DepthEstimator("base", "cuda", fp16=True)
    norm = DepthNormalizer(alpha=0.1)

    # profundidad normalizada, una vez por frame
    dns = []
    L_imgs = []
    R_imgs = []
    for i, (lp, rp) in enumerate(zip(l_paths, r_paths)):
        L = cv2.imread(str(lp))
        R = cv2.imread(str(rp))
        d = depth(L)
        dn = norm(d)
        dns.append(dn.copy())
        L_imgs.append(L)
        R_imgs.append(R)
        if i % 100 == 0:
            print(f"  profundidad {i}/{len(l_paths)}")

    print()
    for frac in MAX_DISP_FRACS:
        max_disp_px = frac * w
        psnrs, ssims = [], []
        for L, R, dn in zip(L_imgs, R_imgs, dns):
            _, R_synth = make_stereo(L, dn, max_disp_px, CONVERGENCE, blur, "cuda",
                                      fill="directional")
            psnrs.append(psnr(R, R_synth, data_range=255))
            ssims.append(ssim(R, R_synth, channel_axis=2, data_range=255))
        psnrs = np.array(psnrs)
        ssims = np.array(ssims)
        print(f"max_disp_frac={frac:.3f} ({max_disp_px:.1f}px)  "
              f"PSNR media={psnrs.mean():.2f}  SSIM media={ssims.mean():.4f}")


if __name__ == "__main__":
    main()
