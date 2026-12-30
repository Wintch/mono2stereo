#!/usr/bin/env python3
"""
profile_pipeline.py - Measures how much each stage of stereo3d.py costs, separately.

Doesn't modify anything: imports the pipeline's real functions and times them
over real frames. Syncs CUDA at every boundary so GPU time isn't attributed to
the following CPU stage.

Usage:
    .venv/bin/python tools/profile_pipeline.py in/leblon.mp4 --width 2048 --frames 12
    .venv/bin/python tools/profile_pipeline.py in/leblon.mp4 --frames 12          # native 4K
"""
import argparse
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stereo3d as S


class T:
    """Per-stage stopwatch, with CUDA synchronization."""

    def __init__(self):
        self.acc = defaultdict(float)
        self.n = defaultdict(int)

    def __call__(self, name):
        self.name = name
        return self

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.acc[self.name] += time.perf_counter() - self.t0
        self.n[self.name] += 1
        return False

    def report(self, frames):
        print(f"\n{'stage':<34} {'ms/frame':>10} {'% of total':>12}  where")
        print("-" * 78)
        total = sum(self.acc.values())
        where = {
            "1 cvtColor BGR->RGB":            "CPU",
            "2 DPTImageProcessor":            "CPU",
            "3 model (forward)":              "GPU",
            "4 interpolate to full-res":      "GPU",
            "5 depth -> CPU (.cpu numpy)":    "transfer",
            "6 np.percentile x2 (normalize)": "CPU",
            "7 cv2.GaussianBlur disparity":   "CPU",
            "8 upload 4 arrays to GPU":       "transfer",
            "9 warp_eye x2 (z-buffer)":       "GPU",
            "10 download 2 eyes to CPU":      "transfer",
            "11 cv2.dilate + inpaint x2 (telea, CPU)": "CPU",
            "11 fill_holes_directional x2 (GPU)":      "GPU",
            "12 pack (remap/hstack)":         "CPU",
            "6t percentile (torch.quantile, GPU)":     "GPU",
            "7t GaussianBlur (S.gaussian_blur_gpu)":  "GPU",
            "8t upload bgr to GPU (transfer)":        "transfer",
            "2t DPTImageProcessor (GPU, device=dev)": "GPU",
        }
        for k in sorted(self.acc, key=lambda x: -self.acc[x]):
            ms = 1000 * self.acc[k] / max(frames, 1)
            print(f"{k:<34} {ms:>10.1f} {100*self.acc[k]/total:>11.1f}%  {where.get(k,'')}")
        print("-" * 78)
        print(f"{'TOTAL (no decode or encode)':<34} {1000*total/max(frames,1):>10.1f}")
        cpu = sum(v for k, v in self.acc.items() if where.get(k) == "CPU")
        gpu = sum(v for k, v in self.acc.items() if where.get(k) == "GPU")
        tr = sum(v for k, v in self.acc.items() if where.get(k) == "transfer")
        print(f"\n  CPU        {1000*cpu/frames:>8.1f} ms/frame   {100*cpu/total:>5.1f}%")
        print(f"  GPU        {1000*gpu/frames:>8.1f} ms/frame   {100*gpu/total:>5.1f}%")
        print(f"  transfer   {1000*tr/frames:>8.1f} ms/frame   {100*tr/total:>5.1f}%")


def read_frames(path, n, width=None):
    # probe() returns (w, h, fps, n_frames), not a dict.
    w, h, _fps, _n = S.probe(path)
    frames = []
    for i, f in enumerate(S.frame_reader(path, w, h, scale_w=width)):
        frames.append(f.copy())
        if len(frames) >= n:
            break
    fh, fw = frames[0].shape[:2]
    return frames, fw, fh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--model", default="base")
    ap.add_argument("--max-disp", type=float, default=0.030)
    ap.add_argument("--convergence", type=float, default=0.4)
    ap.add_argument("--format", default="sbs", choices=["sbs", "vr180"])
    ap.add_argument("--vr-size", type=int, default=2160)
    ap.add_argument("--fill", default="directional", choices=["directional", "telea"],
                    help="directional has been stereo3d.py's real default since "
                         "2026-08-05; telea is the old baseline (cv2.inpaint, CPU)")
    ap.add_argument("--pipeline", default="tensor", choices=["tensor", "legacy"],
                    help="tensor (default): percentile+disparity+blur on GPU, as "
                         "stereo3d.py has done since 2026-08-08 (make_stereo_from_tensor). "
                         "legacy: everything on CPU/numpy, the pre-optimization baseline "
                         "(and what the oVDA path still uses, since it has no forward_tensor)")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frames, w, h = read_frames(a.input, a.frames, a.width)
    print(f"profiling {len(frames)} frames at {w}x{h} ({w*h/1e6:.2f} MP), device={dev}, "
          f"format={a.format}")

    est = S.DepthEstimator(size=a.model, device=dev)
    norm = S.DepthNormalizer(alpha=0.1)
    blur_sigma = w * 0.006
    # NOTE: make_stereo expects max_disp in PIXELS, not as a fraction of width.
    # main() in stereo3d.py does this same conversion.
    max_disp_px = a.max_disp * w
    print(f"max disparity: {max_disp_px:.1f} px  (blur sigma {blur_sigma:.1f} px)")
    vr_maps = S.build_vr180_maps(w, h, a.vr_size, 65.0) if a.format == "vr180" else None
    t = T()

    for i, bgr in enumerate(frames):
        with t("1 cvtColor BGR->RGB"):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # device=dev (item 5, 2026-08-08): the processor uploads before
        # resize/rescale/normalize, so those three run on GPU. Only in the
        # "tensor" pipeline (the real one); "legacy" deliberately stays 100% CPU.
        if a.pipeline == "tensor":
            with t("2t DPTImageProcessor (GPU, device=dev)"):
                inp = est.proc(images=rgb, return_tensors="pt", device=dev)
        else:
            with t("2 DPTImageProcessor"):
                inp = est.proc(images=rgb, return_tensors="pt")
        with t("3 model (forward)"):
            with torch.inference_mode():
                px = inp["pixel_values"].to(est.device, est.dtype)
                pred = est.model(pixel_values=px).predicted_depth
        with t("4 interpolate to full-res"):
            with torch.inference_mode():
                pred = torch.nn.functional.interpolate(
                    pred[:, None].float(), size=(h, w),
                    mode="bicubic", align_corners=False)[0, 0]

        if a.pipeline == "legacy":
            with t("5 depth -> CPU (.cpu numpy)"):
                d = pred.cpu().numpy()
            with t("6 np.percentile x2 (normalize)"):
                dn = norm(d)
            with t("7 cv2.GaussianBlur disparity"):
                half = 0.5 * max_disp_px * (dn - a.convergence)
                half = cv2.GaussianBlur(half, (0, 0), sigmaX=blur_sigma,
                                        sigmaY=blur_sigma * 0.5)
            with t("8 upload 4 arrays to GPU"):
                img_t = torch.from_numpy(np.ascontiguousarray(bgr).copy()).float().to(dev)
                disp_t = torch.from_numpy(np.abs(half)).to(dev)
                sgn_t = torch.from_numpy(np.sign(half)).to(dev)
                depth_t = torch.from_numpy(dn).to(dev)
        else:
            with t("6t percentile (torch.quantile, GPU)"):
                dn_t = norm.call_tensor(pred)
            with t("7t GaussianBlur (S.gaussian_blur_gpu)"):
                half_t = 0.5 * max_disp_px * (dn_t - a.convergence)
                half_t = S.gaussian_blur_gpu(half_t, blur_sigma, blur_sigma * 0.5)
            with t("8t upload bgr to GPU (transfer)"):
                img_t = torch.from_numpy(np.ascontiguousarray(bgr).copy()).float().to(dev)
                disp_t = half_t.abs()
                sgn_t = half_t.sign()
                depth_t = dn_t
        outs, holes = [], []
        with t("9 warp_eye x2 (z-buffer)"):
            for s in (+1.0, -1.0):
                o, hl = S.warp_eye(img_t, disp_t * sgn_t, s, depth_t)
                outs.append(o); holes.append(hl)
        if a.fill == "telea":
            with t("10 download 2 eyes to CPU"):
                eyes_np = [o.clamp(0, 255).byte().cpu().numpy() for o in outs]
                holes_np = [x.cpu().numpy() for x in holes]
            with t("11 cv2.dilate + inpaint x2 (telea, CPU)"):
                eyes = [S.fill_holes(e, hl) for e, hl in zip(eyes_np, holes_np)]
        else:
            with t("11 fill_holes_directional x2 (GPU)"):
                filled = [S.fill_holes_directional(o, hl, s)
                          for o, hl, s in zip(outs, holes, (+1.0, -1.0))]
            with t("10 download 2 eyes to CPU"):
                eyes = [f.clamp(0, 255).byte().cpu().numpy() for f in filled]
        with t("12 pack (remap/hstack)"):
            S.pack(eyes[0], eyes[1], a.format, vr_maps)

        if i == 0:  # discard the first frame (CUDA/cuDNN warm-up)
            t.acc.clear(); t.n.clear()

    t.report(max(len(frames) - 1, 1))
    print(f"\npeak VRAM: {torch.cuda.max_memory_allocated()/2**20:.0f} MiB"
          if dev == "cuda" else "")


if __name__ == "__main__":
    main()
