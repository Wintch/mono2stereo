#!/usr/bin/env python3
"""Same as dav2_jitter.py but prints the per-frame jitter curve instead of just
the aggregate, to compare against ovda_curve.py over the same scene-cut region."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stereo3d import DepthEstimator, DepthNormalizer

FRAMES_DIR = Path(__file__).parent / "frames"
WARMUP = 200


def main():
    frame_paths = sorted(FRAMES_DIR.glob("*.png"))
    depth = DepthEstimator("base", "cuda", fp16=True)
    norm = DepthNormalizer(alpha=0.1)

    eval_maps = []
    for i, p in enumerate(frame_paths):
        bgr = cv2.imread(str(p))
        d = depth(bgr)
        n = norm(d)
        if i >= WARMUP - 1:
            eval_maps.append(n.copy())

    eval_maps = np.stack(eval_maps)
    mean_map = eval_maps.mean(axis=0)
    gx = cv2.Sobel(mean_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mean_map, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)
    edge_mask = grad >= np.percentile(grad, 80)

    diffs = np.abs(np.diff(eval_maps, axis=0))
    per_frame_edge = diffs[:, edge_mask].mean(axis=1)

    print("frame_idx(global),edge_jitter_mean")
    for k, v in enumerate(per_frame_edge):
        global_idx = WARMUP + k
        marker = "  <-- SCENE CUT (286->291)" if 285 <= global_idx <= 291 else ""
        print(f"{global_idx},{v:.4f}{marker}")

    print()
    print(f"overall mean: {per_frame_edge.mean():.4f}")
    idxs = np.arange(len(per_frame_edge)) + WARMUP
    cut_zone = per_frame_edge[(idxs >= 285) & (idxs <= 291)]
    rest = per_frame_edge[~((idxs >= 285) & (idxs <= 291))]
    print(f"mean in cut zone (285-291): {cut_zone.mean():.4f}  (n={len(cut_zone)})")
    print(f"mean outside cut zone:      {rest.mean():.4f}  (n={len(rest)})")


if __name__ == "__main__":
    main()
