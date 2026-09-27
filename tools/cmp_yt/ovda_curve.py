#!/usr/bin/env python3
"""Recomputes oVDA's per-frame jitter curve from the raw .tiff files already
saved, without re-running the model. Useful to see whether the jitter is
concentrated at one specific frame (e.g. a scene cut) or spread evenly."""
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

FRAMES_DIR = Path(__file__).resolve().parent / "frames"
RAW_DIR = Path(__file__).resolve().parent.parent / "ovda_test" / "raw_out_yt"
WARMUP = 200


class DepthNormalizer:
    def __init__(self, alpha=0.1, lo_pct=1.0, hi_pct=99.0):
        self.alpha, self.lo_pct, self.hi_pct = alpha, lo_pct, hi_pct
        self.lo = self.hi = None

    def __call__(self, d):
        lo = float(np.percentile(d, self.lo_pct))
        hi = float(np.percentile(d, self.hi_pct))
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            a = self.alpha
            self.lo = (1 - a) * self.lo + a * lo
            self.hi = (1 - a) * self.hi + a * hi
        rng = max(self.hi - self.lo, 1e-6)
        return np.clip((d - self.lo) / rng, 0.0, 1.0).astype(np.float32)


def main():
    raw_files = sorted(RAW_DIR.glob("*.tiff"))
    ref = cv2.imread(str(sorted(FRAMES_DIR.glob("*.png"))[0]))
    h, w = ref.shape[:2]

    norm = DepthNormalizer(alpha=0.1)
    eval_maps = []
    for i, tf in enumerate(raw_files):
        d_small = tifffile.imread(str(tf)).astype(np.float32)
        d = cv2.resize(d_small, (w, h), interpolation=cv2.INTER_CUBIC)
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
        global_idx = WARMUP + k  # diff k corresponds to the pair (WARMUP+k, WARMUP+k+1)
        marker = "  <-- SCENE CUT (286->291)" if 285 <= global_idx <= 291 else ""
        print(f"{global_idx},{v:.4f}{marker}")

    print()
    print(f"overall mean: {per_frame_edge.mean():.4f}")
    cut_zone = per_frame_edge[(np.arange(len(per_frame_edge)) + WARMUP >= 285) &
                               (np.arange(len(per_frame_edge)) + WARMUP <= 291)]
    rest = per_frame_edge[~((np.arange(len(per_frame_edge)) + WARMUP >= 285) &
                             (np.arange(len(per_frame_edge)) + WARMUP <= 291))]
    print(f"mean in cut zone (285-291): {cut_zone.mean():.4f}  (n={len(cut_zone)})")
    print(f"mean outside cut zone:      {rest.mean():.4f}  (n={len(rest)})")


if __name__ == "__main__":
    main()
