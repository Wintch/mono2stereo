# GPU job pitfalls and performance work

## Two GPU job pitfalls that will silently break a long conversion

These both surfaced running a full 4K conversion (`leblon.mp4`, 2398 frames) with oVDA and cost
three debugging passes to fully root-cause. Anyone running a job that takes more than a few minutes
should read this first.

### 1. System suspend hangs the CUDA context, with no recovery

If the machine enters real suspend/standby while a process is using the GPU, the process comes back
from wake-up alive (sometimes pinning a CPU core at 100%, spinning) but `nvidia-smi
--query-gpu=utilization.gpu` shows a sustained 0% and the job never advances again. It has to be
killed — it does not recover on its own. Confirmed via `systemctl status sleep.target` showing a
recent `Active: inactive (dead) since ...` timestamp at the exact point the job stalled.

**Fix:** wrap any long GPU job with `systemd-inhibit --what=sleep:idle --who="..." --why="..."
your-command...` (no root required; verify with `systemd-inhibit --list`).

### 2. An ffmpeg process with a slow pipe + a second (audio) input leaks RAM without bound

Symptom: the output-writing `ffmpeg` process (`open_writer()` in `stereo3d.py`) climbed to 6-9GB of
RSS and triggered an OOM kill, twice, during a long 4K run.

**The expensive misdiagnosis:** the video codec looked like the obvious suspect. Switching
`libx264` from `-preset medium` to `-preset fast` didn't help (RSS kept climbing). Switching from
software `libx264` to hardware `h264_nvenc`/`hevc_nvenc` looked like it worked for several minutes
(~2GB stable) but the same run later hit 7.7GB of RSS at frame 1161/2398 — the codec was never the
cause, on either attempt.

**Root cause, isolated with a minimal controlled experiment** (a small script feeding synthetic
frames to `ffmpeg` every 0.8s, no `stereo3d.py` or model involved): a command with **two inputs**
(the slow video pipe, plus the original file for audio) and `-shortest` climbed from 46MB to
~300MB of RSS in 40 seconds. The identical command with a single input — no audio, no second file,
no `-shortest` — stayed flat at ~47MB. The RAM growth comes specifically from the combination of a
slow pipe + a second file input + interleaved muxing (`-shortest`), independent of the video codec.

**Fix, already applied in `stereo3d.py`:** `open_writer()` now encodes *video only*, from a single
input (the pipe), with no `-shortest` and no second file, into a temporary `*.video_only.mp4`. Once
the main loop finishes, a separate `mux_audio()` function remuxes the original audio back in with
`-c copy` (a fast, lossless copy, not a re-encode) to produce the final file, and deletes the
temporary. With this change, a full 4K/2398-frame run completed end-to-end with ffmpeg's RSS stable
around ~2.1GB, well past the point (frame 1481) where the previous approach had already reached
7.7GB and was about to be OOM-killed.

**General lesson:** don't assume the cause from a surface symptom — "RAM climbing" pointed at "slow
video codec" twice in a row, and both times that was a red herring. Isolate with a minimal,
controlled experiment before committing to a fix, especially once a first attempted fix "almost but
not quite" works — that's a sign the diagnosis is wrong, not that the same knob needs turning
harder.

## CPU profiling and the ~10x speedup

Measured with `tools/profile_pipeline.py`, which imports the real functions from `stereo3d.py` and times each
pipeline stage with `torch.cuda.synchronize()` at every boundary (first frame discarded as CUDA
warm-up).

### Before: `cv2.inpaint` (Telea) was 73-76% of total time

```
                2048x1152 (2.36MP)      3840x2160 (8.29MP)
                ms/frame    %           ms/frame    %
inpaint x2       283.1    72.8%          1023.2    76.0%
model             44.7    11.5%            45.3     3.4%
upload to GPU     15.1     3.9%            64.6     4.8%
percentiles       14.5     3.7%            68.1     5.1%
processor          9.5     2.4%            30.9     2.3%
GaussianBlur       6.5     1.7%            45.2     3.4%
warp_eye x2        5.3     1.4%            17.4     1.3%
rest              10.4     2.6%            50.8     3.7%
TOTAL            389.1                    1345.7
CPU/GPU split   81.5% / 13.3%           88.5% / 5.1%
```

Two findings that changed priorities:

1. **The depth model's cost is independent of input resolution** — 44.7ms at 2MP vs. 45.3ms at
   8.3MP, essentially identical, because `DPTImageProcessor` rescales to ~518px internally
   regardless of input size. So processing at 4K costs *nothing extra* on the model side; all of
   4K's overhead is CPU post-processing. Corollary: lowering `--width` to "help the GPU" was
   backwards.
2. **The GPU was mostly idle** — 6% utilization by `nvidia-smi`, 13.3% GPU / 81.5% CPU in the
   profile, with peak VRAM of only 567MiB at 2MP and 1058MiB at 4K out of 8192 available. This
   wasn't a hardware ceiling to solve — it was a software one.

### The fix: directional fill replaces `cv2.inpaint` (2026-08-05)

A disocclusion is not random image damage — it's a region that geometrically corresponds to
background, revealed when a foreground object shifts. Telea's inpainting diffuses color inward from
the *entire* hole boundary, including from the foreground object's own edge, which drags foreground
color into what should be background — that's the visible halo artifact. The fix is a directional
GPU sweep (`fill_holes_directional`) that copies from the background side of the hole only,
implemented as a `cummax` along the relevant axis (no loops, stays on GPU); the right eye reuses the
same code by mirroring rather than duplicating it. At the very edge of the frame, where there's no
background on either side, it falls back to an inverse sweep — the one case without a geometrically
correct answer.

Measured end-to-end over 2398 frames of `leblon.mp4`, `--max-disp 0.030`:

| | Telea | Directional | Speedup |
|---|---|---|---|
| `sbs --width 2048` (4096x1152) | 17.9 min - 448 ms/frame | **5.8 min - 146 ms/frame** | **3.07x** |
| `vr180` native (4320x2160) | 60.5 min - 1514 ms/frame | **15.7 min - 392 ms/frame** | **3.86x** |

The gain grows with resolution, since Telea's cost scales with hole *area* (which doubles in linear
size at 4K) while the directional sweep scales linearly with pixel count. Verified in-headset
against the original: "much better" and "the edges look much better."

Two unplanned side benefits: the directional fill is **more temporally stable** (it copies
already-consistent background pixels instead of recomputing a diffusion over a hole shape that
changes every frame, so it doesn't flicker), and the 3D effect reads as **slightly less intense
without being a loss** — the disparity itself is bit-identical; what changed is that Telea's halo
was adding spurious contrast at exactly the edge where the eye reads depth, so some of the
perceived "effect" was actually an artifact. If more intensity is wanted back, the free knob is the
player's on-screen width control (see the SBS packing note in
[docs/format-comparison.md](format-comparison.md)), not `--max-disp`.

### Further GPU-side optimization (2026-08-08)

With the CPU/GPU split now closer (38.8% CPU / 48.1% GPU at 2048px, but CPU still dominant at 4K —
57.6%), five more stages moved to GPU tensors, in order of measured impact:

- Percentile computation via `torch.quantile` (sampling 1 in 16 pixels)
- `cv2.GaussianBlur` -> separable convolution in torch
- Uploading only the raw `bgr` array to GPU, with `abs`/`sign`/normalization done GPU-side
- `DPTImageProcessor` running on GPU (the installed `transformers` version already supports a
  `device=` kwarg backed by torchvision, so this was a one-line change)

Each change was validated against the previous pipeline on the same clip via frame-by-frame diff
before being accepted (all changes stayed under ~0.03% of pixels visibly different, concentrated at
subject edges — expected quantization/blur approximation noise, not a regression). The original
numpy-based `make_stereo`/`DepthEstimator.__call__`/`DepthNormalizer.__call__` were left untouched
so the various `tools/` comparison scripts keep working; `stereo3d.py` itself uses the new
tensor-based path for Depth Anything V2 (oVDA still uses the numpy path — it doesn't have a tensor
variant, since nothing needed it yet).

Cumulative result, measured with `profile_pipeline.py --pipeline tensor`:

| | 2048px | 4K native |
|---|---|---|
| Baseline (Telea, pre-optimization) | 571.3 ms/frame | 1514 ms/frame |
| After directional fill only | ~389 ms/frame | ~1346 ms/frame |
| After percentile/blur/upload GPU-ification | 91.7 ms/frame | 210.8 ms/frame |
| After `DPTImageProcessor` on GPU too | **70.0 ms/frame** | **153.2 ms/frame** |

**End-to-end result: ~8.2x faster at 2048px, ~9.9x faster at 4K**, versus the original
`cv2.inpaint`-based pipeline. A 40-second 4K clip that used to take ~60 minutes now takes ~1.7
minutes. Verified with a real end-to-end `stereo3d.py` run too (not just the profiler): 300 frames
at 4K `sbs-half`, 78.8s total including decode/encode/mux, matching the profiled improvement.

What's left in the profile at 4K is the model's own forward pass (~41ms, GPU — not much room
without changing model size/precision) and uploading the raw `bgr` array (~30ms, transfer-bound —
already down to one array). Batching multiple frames through the model at once (the GPU sits well
under saturation) remains unevaluated — `profile_pipeline.py` profiles one frame at a time and doesn't
currently support measuring a batched path.

## Real-world throughput reference (RTX 3060 Ti, 8GB)

Measured wall-clock time of the actual `python stereo3d.py` process (not queue time) across a batch
of real conversions:

| Format / resolution | ms/frame band |
|---|---|
| `sbs` full, 1080p native | **91-100 ms/frame**, consistently, regardless of content |
| `vr180`, 4K native | **227-255 ms/frame** — about 2.5x the 1080p SBS cost, not the full 4x its pixel-area difference would suggest (VR180 only processes one eye through the warp before the equirect remap) |

Neither the GPU nor the CPU reaches 100% utilization during a normal run — there's headroom left
for further optimization (see "Further GPU-side optimization" above); a faster GPU would help, but
is the largest and most expensive lever, not a same-day change.

One methodology note that cost real confusion once: when timing chained/queued jobs, always use the
actual compute start time (or the previous job's output `mtime`, for a chain), never the time the
`.log` file was created — a job that waits in a queue for hours will otherwise report a nonsensical
"ms/frame" number that's actually mostly queue-wait time.
