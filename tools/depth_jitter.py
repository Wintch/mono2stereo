#!/usr/bin/env python3
"""
Measures the temporal jitter of Depth Anything V2's raw depth map over a short
segment of in/leblon.mp4, separating the edge region (high gradient) from the
flat region. Goal: see whether the "jelly" look at subject edges comes from
the depth model itself (no per-pixel smoothing) or from another stage. See
"The game at the edges" in NOTES.md.

Usage:
    .venv/bin/python tools/depth_jitter.py
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from stereo3d import DepthEstimator, DepthNormalizer, probe

SRC = REPO_ROOT / "in" / "leblon.mp4"
START_SEC = 15.0   # inside the segment already used (40s), avoids the very start
N_FRAMES = 24
OUT_DIR = REPO_ROOT / "out" / "depth_jitter"


def read_frames(path, w, h, start_sec, n):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start_sec), "-i", str(path),
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, check=True)
    nbytes = w * h * 3
    buf = p.stdout
    frames = []
    for i in range(n):
        chunk = buf[i * nbytes:(i + 1) * nbytes]
        if len(chunk) < nbytes:
            break
        frames.append(np.frombuffer(bytearray(chunk), np.uint8).reshape(h, w, 3))
    return frames


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w, h, fps, n = probe(SRC)
    print(f"leblon.mp4: {w}x{h} @ {fps:.2f}fps, {n} frames")
    frames = read_frames(SRC, w, h, START_SEC, N_FRAMES)
    print(f"read {len(frames)} frames starting at t={START_SEC}s")

    depth = DepthEstimator("base", "cuda", fp16=True)
    norm = DepthNormalizer(alpha=0.1)

    raw_maps = []
    norm_maps = []
    for bgr in frames:
        d = depth(bgr)
        raw_maps.append(d)
        norm_maps.append(norm(d).copy())

    raw_maps = np.stack(raw_maps)
    norm_maps = np.stack(norm_maps)

    # edge mask: Sobel gradient over the temporal mean of the normalized map
    mean_map = norm_maps.mean(axis=0)
    gx = cv2.Sobel(mean_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mean_map, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)
    thresh = np.percentile(grad, 80)
    edge_mask = grad >= thresh
    flat_mask = ~edge_mask
    print(f"edge pixels: {edge_mask.sum()} ({100*edge_mask.mean():.1f}%)  "
          f"flat: {flat_mask.sum()} ({100*flat_mask.mean():.1f}%)")

    diffs = np.abs(np.diff(norm_maps, axis=0))  # (N-1, H, W), already normalized 0-1
    edge_jitter = diffs[:, edge_mask].mean()
    flat_jitter = diffs[:, flat_mask].mean()
    edge_jitter_p95 = np.percentile(diffs[:, edge_mask], 95)
    flat_jitter_p95 = np.percentile(diffs[:, flat_mask], 95)

    print()
    print(f"mean jitter  (|d[t+1]-d[t]|, normalized 0-1)")
    print(f"  edge:  {edge_jitter:.4f}   p95={edge_jitter_p95:.4f}")
    print(f"  flat:  {flat_jitter:.4f}   p95={flat_jitter_p95:.4f}")
    print(f"  edge/flat ratio: {edge_jitter/flat_jitter:.2f}x  (p95: {edge_jitter_p95/flat_jitter_p95:.2f}x)")

    # visualization: mean jitter heatmap + edge mask + a reference frame
    jitter_mean_map = diffs.mean(axis=0)
    jheat = (np.clip(jitter_mean_map / (jitter_mean_map.max() + 1e-6), 0, 1) * 255).astype(np.uint8)
    jheat_color = cv2.applyColorMap(jheat, cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(OUT_DIR / "jitter_heatmap.png"), jheat_color)

    edge_vis = (edge_mask * 255).astype(np.uint8)
    cv2.imwrite(str(OUT_DIR / "edge_mask.png"), edge_vis)

    cv2.imwrite(str(OUT_DIR / "ref_frame.png"), frames[0])

    # overlay: heatmap over the reference frame
    ref_small = frames[0]
    overlay = cv2.addWeighted(ref_small, 0.5, jheat_color, 0.5, 0)
    cv2.imwrite(str(OUT_DIR / "jitter_overlay.png"), overlay)

    print(f"\nimages in {OUT_DIR}")


if __name__ == "__main__":
    main()
