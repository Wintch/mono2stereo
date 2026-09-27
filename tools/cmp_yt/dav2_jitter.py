#!/usr/bin/env python3
"""
Jitter of Depth Anything V2 + EMA over a full clip (streaming, without loading
everything into RAM), measuring only in a final window after a warmup so the
EMA is in a stable regime. Comparable with tools/cmp_yt/ovda_jitter.py over the
same frame set.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stereo3d import DepthEstimator, DepthNormalizer

FRAMES_DIR = Path(__file__).parent / "frames"
OUT_DIR = Path(__file__).parent / "out"
WARMUP = 200
EVAL = 100  # last EVAL frames, after WARMUP, are used for the metrics


def main():
    frame_paths = sorted(FRAMES_DIR.glob("*.png"))
    print(f"{len(frame_paths)} frames in {FRAMES_DIR}")
    assert len(frame_paths) >= WARMUP + EVAL + 1, "not enough frames for warmup+eval"

    depth = DepthEstimator("base", "cuda", fp16=True)
    norm = DepthNormalizer(alpha=0.1)

    eval_maps = []
    ref_frame = None
    for i, p in enumerate(frame_paths):
        bgr = cv2.imread(str(p))
        if i == WARMUP:
            ref_frame = bgr
        d = depth(bgr)
        n = norm(d)
        if i >= WARMUP - 1:  # -1 to have the frame right before the eval window starts, for diffing
            eval_maps.append(n.copy())
        if i % 50 == 0:
            print(f"  frame {i}/{len(frame_paths)}")

    eval_maps = np.stack(eval_maps)  # [EVAL+1, H, W]
    print(f"evaluation window: {eval_maps.shape[0]-1} frames (after {WARMUP}-frame warmup)")

    mean_map = eval_maps.mean(axis=0)
    gx = cv2.Sobel(mean_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mean_map, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)
    thresh = np.percentile(grad, 80)
    edge_mask = grad >= thresh
    flat_mask = ~edge_mask
    print(f"edge pixels: {edge_mask.sum()} ({100*edge_mask.mean():.1f}%)  "
          f"flat: {flat_mask.sum()} ({100*flat_mask.mean():.1f}%)")

    diffs = np.abs(np.diff(eval_maps, axis=0))
    edge_jitter = diffs[:, edge_mask].mean()
    flat_jitter = diffs[:, flat_mask].mean()
    edge_jitter_p95 = np.percentile(diffs[:, edge_mask], 95)
    flat_jitter_p95 = np.percentile(diffs[:, flat_mask], 95)

    print()
    print("mean jitter (|d[t+1]-d[t]|, normalized 0-1) -- Depth Anything V2 Base + EMA")
    print(f"  edge:  {edge_jitter:.4f}   p95={edge_jitter_p95:.4f}")
    print(f"  flat:  {flat_jitter:.4f}   p95={flat_jitter_p95:.4f}")
    print(f"  edge/flat ratio: {edge_jitter/flat_jitter:.2f}x  (p95: {edge_jitter_p95/flat_jitter_p95:.2f}x)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jitter_mean_map = diffs.mean(axis=0)
    jheat = (np.clip(jitter_mean_map / (jitter_mean_map.max() + 1e-6), 0, 1) * 255).astype(np.uint8)
    jheat_color = cv2.applyColorMap(jheat, cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(OUT_DIR / "jitter_heatmap_dav2.png"), jheat_color)
    overlay = cv2.addWeighted(ref_frame, 0.5, jheat_color, 0.5, 0)
    cv2.imwrite(str(OUT_DIR / "jitter_overlay_dav2.png"), overlay)
    edge_vis = (edge_mask * 255).astype(np.uint8)
    cv2.imwrite(str(OUT_DIR / "edge_mask_dav2.png"), edge_vis)
    print(f"\nimages in {OUT_DIR}")


if __name__ == "__main__":
    main()
