#!/usr/bin/env python3
"""
Real ground truth: takes the LEFT eye of a real stereo clip (Avatar 2, SBS 3D
downloaded from YouTube), runs it through the 2D->3D conversion pipeline exactly
as stereo3d.py does (Depth Anything V2 + EMA + make_stereo/DIBR), and compares
the synthesized RIGHT eye against the REAL right eye. Measures PSNR/SSIM per
frame.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stereo3d import DepthEstimator, DepthNormalizer, make_stereo

BASE = Path(__file__).parent
FRAMES_L = BASE / "frames_L"
FRAMES_R = BASE / "frames_R"
OUT_DIR = BASE / "out"

MAX_DISP_FRAC = 0.022
CONVERGENCE = 0.4
BLUR_FRAC = 0.006


def main():
    l_paths = sorted(FRAMES_L.glob("*.png"))
    r_paths = sorted(FRAMES_R.glob("*.png"))
    assert len(l_paths) == len(r_paths)
    print(f"{len(l_paths)} frame pairs")

    w = cv2.imread(str(l_paths[0])).shape[1]
    max_disp_px = MAX_DISP_FRAC * w
    blur = BLUR_FRAC * w
    print(f"max_disp={max_disp_px:.1f}px conv={CONVERGENCE} blur={blur:.1f}px")

    depth = DepthEstimator("base", "cuda", fp16=True)
    norm = DepthNormalizer(alpha=0.1)

    psnrs, ssims = [], []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for i, (lp, rp) in enumerate(zip(l_paths, r_paths)):
        L = cv2.imread(str(lp))
        R_real = cv2.imread(str(rp))
        d = depth(L)
        dn = norm(d)
        _, R_synth = make_stereo(L, dn, max_disp_px, CONVERGENCE, blur, "cuda",
                                  fill="directional")
        p = psnr(R_real, R_synth, data_range=255)
        s = ssim(R_real, R_synth, channel_axis=2, data_range=255)
        psnrs.append(p)
        ssims.append(s)
        if i % 50 == 0:
            print(f"  frame {i}/{len(l_paths)}  psnr={p:.2f}  ssim={s:.4f}")
        if i in (0, 100, 200, 300, 400):
            comp = np.hstack([R_real, R_synth, cv2.absdiff(R_real, R_synth)])
            cv2.imwrite(str(OUT_DIR / f"dav2_gt_frame{i:04d}.png"), comp)

    psnrs = np.array(psnrs)
    ssims = np.array(ssims)
    print()
    print("Depth Anything V2 Base + EMA -- ground truth vs real right eye")
    print(f"  PSNR: mean={psnrs.mean():.2f}  median={np.median(psnrs):.2f}  min={psnrs.min():.2f}")
    print(f"  SSIM: mean={ssims.mean():.4f}  median={np.median(ssims):.4f}  min={ssims.min():.4f}")
    np.savez(str(OUT_DIR / "dav2_gt_scores.npz"), psnr=psnrs, ssim=ssims)
    print(f"\nscores saved to {OUT_DIR / 'dav2_gt_scores.npz'}")
    print(f"composites in {OUT_DIR}")


if __name__ == "__main__":
    main()
