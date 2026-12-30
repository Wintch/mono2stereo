# mono2stereo

Convert ordinary monocular 2D video into stereoscopic 3D / VR180, using a monocular
depth-estimation model plus depth-image-based rendering (DIBR) to synthesize a second eye.

The goal is the classic "3D video" / VR180 effect for watching regular footage in a headset or on
a 3D-capable display — not full scene reconstruction or 3D assets. Given a flat video, the
pipeline estimates a depth map per frame, warps it into a left/right pair (or packs it for VR180),
fills the disocclusion holes left behind, and re-encodes with the original audio.

## How it works

1. `ffmpeg` decodes the input to raw video.
2. [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) estimates an inverse
   depth map per frame (default). An alternative online model,
   [oVDA](https://github.com/FriedFeid/OnlineVideoDepthAnything) (online Video Depth Anything,
   `--model ovda-c16`/`ovda-c8`; optional, see [Optional: oVDA](#optional-ovda)) is also supported for content with slow, continuous camera pans.
3. The per-frame depth range is stabilized with an EMA over percentiles (not the raw map), to
   avoid flicker without introducing ghosting.
4. DIBR: `disparity = max_disp * (normalized_depth - convergence)`. Each eye is forward-warped
   with a z-buffer, and the disocclusion holes are filled with a directional GPU sweep from the
   background side (`--fill directional`, default — see [docs/gpu-and-performance.md](docs/gpu-and-performance.md)
   for why this replaced `cv2.inpaint`).
5. `ffmpeg` re-encodes with NVENC (or with x264/x265 where NVENC does not work) and remuxes the
   original audio back in.

## Quickstart

You need Linux, Python 3.11 to 3.13 with `venv`, `ffmpeg` and `ffprobe`, and about 8 GB of free
disk. On Debian 13: `sudo apt install git python3-venv ffmpeg`. An NVIDIA GPU with 4 GB or more is
strongly recommended; without one everything still works, about 20 to 30 times slower.

```bash
git clone https://github.com/Wintch/mono2stereo.git
cd mono2stereo
bash setup.sh
```

This detects whether a CUDA-capable GPU is available (via `nvidia-smi`), creates a `.venv`,
installs `torch`/`torchvision` from the correct index for your GPU, installs the rest of the
dependencies, and runs a self-test. It downloads ~2.9 GB (mostly `torch`; much less without an
NVIDIA GPU). The first conversion also downloads the depth model (about 400 MB for `base`).

Try it on a few frames first:

```bash
.venv/bin/python stereo3d.py your_video.mp4 --format anaglyph --frames 20
```

Anaglyph can be checked on any monitor with red/cyan glasses — no headset needed to sanity-check
that the depth and disparity look right before committing to a full run.

Then a real conversion. Recommended for ordinary flat/cinematic source, based on the finding
below — flat side-by-side, matching the source's native width for a landscape ~16:9 per-eye image:

```bash
.venv/bin/python stereo3d.py your_video.mp4 --format sbs --width 1920 -o out/your_video_sbs.mp4
```

### Useful flags

| Flag | Default | What it does |
|---|---|---|
| `--format` | `sbs-half` | `sbs` (full width per eye), `sbs-half` (squeezed, half width per eye), `tb` (top/bottom), `anaglyph`, `vr180`. See [docs/format-comparison.md](docs/format-comparison.md) for which one to pick. |
| `--model` | `base` | `small` / `base` / `large` (Depth Anything V2 sizes) or `ovda-c16` / `ovda-c8` (oVDA). See [docs/depth-model-comparison.md](docs/depth-model-comparison.md). |
| `--width` | native | Rescale the input before processing. Mainly a CPU/throughput lever, not VRAM (see [docs/gpu-and-performance.md](docs/gpu-and-performance.md)) — the model's own cost is resolution-independent. |
| `--max-disp` | `0.022` | 3D intensity, as a fraction of frame width. `0.015` subtle, `0.035` aggressive; beyond ~`0.04` causes eye strain. |
| `--convergence` | `0.4` | Screen-plane placement: low = everything pops out, high = everything sinks in. |
| `--fill` | `directional` | Disocclusion fill. `directional` sweeps from the background side on GPU (fast, no halo); `telea` is the original `cv2.inpaint` (slower, produces a halo). |
| `--vr-size`, `--vr-fov` | `1920`, `65.0` | Per-eye canvas size and assumed horizontal FOV, only for `--format vr180`. |
| `--frames N` | all | Process only the first N frames — for quick iteration. |
| `--model-path` | — | Local weights path; falls back to `./models/` then Hugging Face. |
| `--encoder` | `auto` | `auto` uses NVENC if it works on this machine and x264/x265 otherwise; `nvenc` and `cpu` force one. |
| `--cpu`, `--fp32` | off | Run the depth model on the CPU, or disable mixed precision. |

Run `python stereo3d.py --help` for the complete list.

Depth Anything V2 weights are fetched from Hugging Face at pinned commits (`DepthEstimator.REVISIONS`
in `stereo3d.py`) unless they are already in `./models/`.

### Optional: oVDA

oVDA is not bundled and not installed by `setup.sh`. **Its license is mixed: the Video Depth
Anything part is Apache 2.0, the rest is `NC-SA-UHDV1.0` (non-commercial).** Using
`--model ovda-*` means accepting that license; the default models are not affected. To set it up
at the commit this project was tested with:

```bash
git clone https://github.com/FriedFeid/OnlineVideoDepthAnything.git tools/ovda_test
git -C tools/ovda_test checkout 4173c24e22f528062a0cf8ae235c58a5d4376a74
# download oVDA_c16.pth / oVDA_c8.pth from https://huggingface.co/FriedFeid/oVDA into
# tools/ovda_test/checkpoints/, then check them against the files tested here:
sha256sum tools/ovda_test/checkpoints/*.pth
# ea531d53a1135a443bafcf106a175b26a6519c05ccc1e994d74e46159e14b7cb  oVDA_c16.pth
# af3788fbc6517704d3430ee1886f27e648b8d61e2da10b739b3bb59f4e8f585d  oVDA_c8.pth
.venv/bin/pip install einops easydict imageio natsort matplotlib
```

Checkpoints are loaded with `torch.load(..., weights_only=True)`.

## Watching the output in a headset

All the in-headset A/B testing behind this project's findings was done with a self-built
360/VR180 player (a patched `hello_xr`) running on an HP Reverb G2 under Linux/Monado — see
[reverb-g2](https://github.com/Wintch/reverb-g2), specifically
[docs/02-player-360.md](https://github.com/Wintch/reverb-g2/blob/main/docs/02-player-360.md).
Any player that supports SBS/VR180 and lets you pick the projection per file should work; that
one is just what these results were validated against.

[`tools/view-in-headset.sh`](tools/view-in-headset.sh) wraps that player's `play360.sh` and works
around the packing trap described in [docs/format-comparison.md](docs/format-comparison.md): it forces the right projection/eye-layout flags instead
of trusting the player's own filename/aspect-ratio guess, which is exactly what misreads a flat
SBS output as VR180.

## Key findings so far

This project has run a series of head-to-head comparisons — VRAM probes, PSNR/SSIM against real
stereo/VR180 ground truth, and blind A/B tests in a real headset — to answer two questions: which
depth model gives the best result, and which output format to actually ship. Full detail and raw
numbers live in `docs/`; summary:

- **Depth model: Depth Anything V2 (the default) wins.** In a real, blind headset A/B it beat
  oVDA in both VR180 and SBS. Static-quality metrics (PSNR/SSIM against real stereo/VR180 footage)
  came out statistically tied between the two, but DAv2 had a small, consistent edge with a much
  larger model; oVDA remains available (`--model ovda-c16`/`ovda-c8`) as an option for content
  with slow, continuous panning, where its temporal consistency can help. A separate generative
  disocclusion-fill candidate, M2SVid, fits in 8GB of VRAM but did not show a clear quality win on
  a rough own-content test and is still unverified in a headset. Details:
  [docs/depth-model-comparison.md](docs/depth-model-comparison.md).
- **Output format: flat SBS beats VR180 for ordinary flat/cinematic source.** A blind in-headset
  A/B favored flat side-by-side over VR180 — sharper, and without the geometric warping VR180
  imposes on footage that wasn't shot in 180°. Use `--format sbs` with a landscape ~16:9 per-eye
  aspect ratio (match `--width` to the source's native width); reserve `--format vr180` for
  footage actually captured with a real 180° camera. There's also a packing trap: a portrait
  per-eye output (taller than wide) gets misdetected by players as spherical content and appears
  stretched — never emit portrait per-eye. Details: [docs/format-comparison.md](docs/format-comparison.md).

See also [docs/gpu-and-performance.md](docs/gpu-and-performance.md) for GPU job pitfalls
(suspend-to-RAM hanging CUDA, an ffmpeg RAM-leak trap) and the CPU-profiling work that made the
pipeline ~10x faster, and [docs/known-issues.md](docs/known-issues.md) for open bugs and pending
items.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

They cover reading and writing video (rotated phone clips, odd sizes, damaged files, machines
without NVENC, audio that has to be converted) and need neither a GPU nor the depth model. The
scripts in `tools/cmp_*` and `tools/depth_jitter.py` are the ones behind the comparisons in `docs/`:
they expect frames or clips that are not in the repository, and some need `scikit-image` or
`tifffile`.

## Known limitations

- **Burned-in watermarks/logos float.** The depth model reads them as near objects, detached from
  the background — remove them from the source first if possible.
- **Disocclusions are invented**, not real geometry (inpainting/directional fill).
- **HDR is not tone mapped.** HDR10 and HLG sources come out washed out: convert them to SDR first.
- **Depth is relative, not metric** — a hard scene cut can produce a visible depth jump.
- **`--format vr180` does not capture real 180° geometry.** It projects a flat rectilinear frame
  onto a 180° canvas — a curved virtual screen with stereo, not footage shot in 180°. See
  [docs/format-comparison.md](docs/format-comparison.md) for when to use it anyway.

## License

MIT — see [LICENSE](LICENSE). Some vendored tooling under `tools/` (e.g. `tools/spatial-media`,
a clone of Google's [spatial-media](https://github.com/google/spatial-media)) carries its own
upstream license; see the respective subdirectory. The optional oVDA model is a separate download
under its own, partly non-commercial license (see [Optional: oVDA](#optional-ovda)).
