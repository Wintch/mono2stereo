# Depth model comparison: Depth Anything V2 vs oVDA vs M2SVid

This project's core weak point is disocclusion filling at the edges of subjects — where an object
in the foreground shifts and reveals background that was never captured. Several depth-estimation
and fill approaches were evaluated to see if any of them fix this cleanly. Short version: none of
them was an automatic, unqualified win — every candidate traded one weakness for another.

## The landscape (surveyed 2026-08-04/06)

Depth-model / fill candidates baking a stereo pair the same way this project does (forward
splatting + occlusion mask):

- **StereoCrafter** (TencentARC) — generates missing content with a Stable Video Diffusion model
  fine-tuned for stereo inpainting, instead of diffusing/copying. **Ruled out**: its README
  publishes no VRAM figures, but its own issue tracker shows out-of-memory reports even on a 24GB
  RTX 4090 (#19, #23, #36, #42). Its upstream depth stage, DepthCrafter, alone needs ~26GB for
  inference at just 1024×576 — far from workable on an 8GB card.
- **M2SVid** (Google Research, 3DV 2026) — end-to-end, single diffusion step, no iterative
  refinement; reported 6x faster than StereoCrafter. See below — this one got probed locally.
- **Video Depth Anything** / **oVDA** (online variant, Depth Anything's temporal-consistency
  successor) — a drop-in replacement for the depth stage, with a spatio-temporal head instead of
  this project's EMA-over-percentiles patch. See below — this one got ported to production and
  tested in a headset.

Two other angles were surveyed but not pursued: "Family B" (live in-headset depth reprojection via
a ReShade-style shader, e.g. SuperDepth3D/Depth3D) would add real motion parallax but needs 6DoF
head tracking, which the current headset stack doesn't have; and `StereoMaster`/`VisionDepth3D`,
GUI wrappers around similar stacks, were noted but never evaluated.

## oVDA: four rounds of comparison against Depth Anything V2

**VRAM (measured on an RTX 3060 Ti, 8GB, 2026-08-06).** oVDA-small comfortably fits as long as its
internal working resolution stays around 1080p:

| `--input_size` requested | Actual resolution used | Peak VRAM (allocated / reserved) | Result |
|---:|---:|---:|:--|
| 518  | 518×924   | 0.37 GB / 0.51 GB | OK |
| 924  | 924×1638  | 1.92 GB / 3.00 GB | OK |
| 1080 | 1092×1918 | 3.39 GB / 5.25 GB | OK |
| 1512 | 1512×2688 | — | **OOM** (needed 4.81GB more than the 7.66GB usable) |
| 2160 | 2170×3836 (~4K native) | — | **OOM** (needed 20.16GB) |

Since the depth prediction is rescaled back to the source resolution anyway, running oVDA at
~1080p internally and upscaling the depth map to 4K is exactly the pattern Depth Anything V2
already uses in this pipeline — so this is a viable substitution, unlike StereoCrafter.

**Round 1 — temporal jitter on `leblon.mp4`** (slow continuous drone pan over a beach), using
`tools/depth_jitter.py` (24 consecutive frames, same EMA normalizer, edge mask by Sobel gradient
at the 80th percentile):

| | Depth Anything V2 Base + EMA | oVDA-small c16 + same EMA |
|---|---:|---:|
| edge jitter (mean) | 0.0134 | 0.0120 (-10%) |
| edge jitter (p95) | 0.0476 | 0.0369 (-22%) |
| flat jitter (mean) | 0.0026 | 0.0022 (-15%) |
| flat jitter (p95) | 0.0124 | 0.0093 (-25%) |
| edge/flat ratio | 5.24x | 5.49x |

A real but moderate improvement — less jitter everywhere, but the structural problem (edges
jitter far more than flat regions) doesn't improve proportionally. Two biases favor oVDA here:
its checkpoint is 29M params vs. DAv2's much larger *Base*, and the window is short enough that
oVDA's temporal cache (size 16) may not have filled yet.

**Round 2 — a different, faster-cut clip** (13s of a Top Gun: Maverick cockpit scene, 200-frame
warmup + ~112-frame evaluation window, to let both the EMA and oVDA's cache reach steady state):

| | Depth Anything V2 Base + EMA | oVDA-small c16 + same EMA |
|---|---:|---:|
| edge jitter (mean) | 0.0164 | 0.0199 (+21%) |
| edge jitter (p95) | 0.0476 | 0.0798 (+68%) |
| flat jitter (mean) | 0.0108 | 0.0142 (+31%) |
| flat jitter (p95) | 0.0202 | 0.0448 (+122%) |
| edge/flat ratio | 1.52x | 1.40x |

Reversed — oVDA is now worse across the board. The evaluation window happened to include a real
scene cut (frames 286-289). Isolating it:

| | Depth Anything V2 | oVDA-small c16 |
|---|---:|---:|
| edge jitter at the cut (n=7) | 0.0452 | 0.0637 |
| edge jitter outside the cut (n=105) | 0.0145 | 0.0169 (+17%) |
| peak at the exact cut frame | 0.2609 | 0.2605 |

Both models spike to almost the same peak at the cut itself, but Depth Anything V2 recovers by the
very next frame (0.0176) while oVDA keeps "ringing" for two more frames (0.2605 -> 0.0886 -> back
to ~0.02) because its temporal cache keeps blending features from the previous shot. Even
excluding the cut entirely, oVDA is still ~17% worse on this clip. Conclusion: oVDA's quality
depends heavily on content — it wins on slow continuous pans, loses on faster/edited content, and
has a scene-cut weakness Depth Anything V2 (no temporal memory) simply doesn't have. This project's
actual material is continuous drone footage without cuts, so that specific weakness likely doesn't
apply, but it's worth keeping in mind.

**Round 3 — real ground truth, not a proxy** (2026-08-06): a real stereo trailer (Avatar: The Way
of Water teaser, confirmed SBS via `stereo_mode: left_right` metadata) was split into its real
left/right eyes. The real left eye was run through the actual pipeline (depth -> EMA -> DIBR with
project-default parameters) to synthesize a right eye, compared pixel-for-pixel against the real
right eye (PSNR/SSIM, 450 frames):

| | Depth Anything V2 Base + EMA | oVDA-small c16 |
|---|---:|---:|
| PSNR mean | 28.82 dB | 28.65 dB |
| PSNR median | 26.60 dB | 26.79 dB |
| SSIM mean | 0.8096 | 0.8051 |
| SSIM median | 0.8063 | 0.7880 |

Statistically significant (paired Wilcoxon, p<0.0001 — n=450 is large enough to detect tiny
differences) but practically negligible: 0.17dB mean PSNR difference against a 0.93dB
frame-to-frame noise floor (5x smaller than the noise), 0.0045 SSIM against a 0.020 noise floor.
DAv2 wins on 264/450 frames (59%) — barely above chance. **The two models are practically
equivalent on static reconstruction quality**, and DAv2 achieves this with far more parameters
than oVDA-small (29M) — oVDA's real differentiator is temporal behavior, which this per-frame
test can't capture by design.

**Round 4 — VR180 ground truth** (2026-08-06): attempted the same ground-truth approach on real
VR180 footage (an infinity pool clip). Blocker: YouTube VR180 files use a proprietary mesh
projection (`ytmp`), not standard equirectangular — approximated using the same equirect formula
`stereo3d.py`'s `build_vr180_maps` already uses. The approximation validated well in the distant
part of the frame (PSNR 41.1dB / SSIM 0.98, where true disparity is near zero), but the chosen
framing had huge foreground loungers with ~50px of real disparity, far beyond the pipeline's
generic `max_disp` (0.022 * 1280 = ~28px):

| | raw baseline (real L vs R, no model) | Depth Anything V2 Base + EMA | oVDA-small c16 |
|---|---:|---:|---:|
| PSNR mean | 16.91 dB | 16.65 dB | 16.70 dB |
| SSIM mean | 0.5375 | 0.5238 | 0.5231 |

All three are statistically indistinguishable in practice — depth-based synthesis doesn't improve
over doing nothing at all in this particular framing. This isn't a depth-model failure: a sweep of
`max_disp_frac` from 0.022 to 0.13 showed quality is flat up to ~0.06 and monotonically *worsens*
beyond that — raising `max_disp` never helps here. The real cause is residual geometric error in
approximating the proprietary mesh as equirect (the "ground truth" itself has background
misalignment near the camera), not a depth-quality or calibration problem. Between the two depth
models, another statistical tie. **Conclusion: don't touch the `max_disp` default (0.022) based on
this — the sweep shows it's close to optimal, and this particular clip can't discriminate between
depth models because the dominant error is geometric, not depth-related.**

## The in-headset verdict (2026-08-07)

The decisive comparison — the one four rounds of metrics couldn't settle — was a real, blind A/B
in the headset (HP Reverb G2), alternating between DAv2 and oVDA conversions of the same clips
without knowing which was which beforehand.

**Depth Anything V2 won both rounds.** VR180 round (a short clip): "focusing on subject is better,
less doubling on edges. Clear win." SBS round (`leblon.mp4`): more subtle, but DAv2 won again.

This goes against the hypothesis that motivated testing oVDA in the first place — that its
temporal consistency would read as less "jelly" at subject edges. In practice, the opposite
happened: edge doubling was *worse* with oVDA. This lines up with what the metrics already hinted
at: oVDA-small's 29M parameters lose spatial edge detail against DAv2's much larger Base model (no
equivalently-sized oVDA checkpoint exists), and oVDA's temporal advantage isn't universal — it
depends on the content having continuous, cut-free motion.

**Decision: Depth Anything V2 Base remains the pipeline default.** oVDA stays available
(`--model ovda-c16`/`ovda-c8`) for content where its temporal profile might pay off (very slow,
continuous pans), but isn't promoted. This also means oVDA's `NC-SA-UHDV1.0` (non-commercial)
license component only applies to users who explicitly opt into that flag.

## M2SVid: generative disocclusion fill

M2SVid replaces just the fill stage — it synthesizes the right eye from (left eye + depth-warped
reprojection + occlusion mask), not the whole pipeline, and doesn't need its own depth model:
`stereo3d.py`'s existing `DepthEstimator` + `DepthNormalizer` already produce exactly the `.npz`
format (`depth[T,H,W]`, 0..1 inverse relative depth) its `warping.py` stage expects.

**Constraints:** trained at 512x512 (dimensions must be divisible by 64); a hard limit of 25 frames
per pass (`generate()` raises `NotImplementedError` beyond that) with no tiling/stitching code
actually shipped despite the README mentioning it; the official inference script has a
loading-order bug (`.cuda().half()` uploads fp32 weights, ~9GiB, before casting — guaranteed OOM
on 8GB even though the model itself fits).

**VRAM probe result (2026-08-07, RTX 3060 Ti, clean GPU): fits — peak 6.70 GiB allocated** for
512x512x25 frames, ~48s wall time including model load (it's a single diffusion step, hence fast).
Getting there needed five non-numerical memory adaptations, none of which change the model's
output: `.half()` on CPU before `.cuda()`; VAE encode chunked to 1 frame at a time; an
`IdentityGuider` in place of the default classifier-free guidance (mathematically equivalent at
scale 1.0, halves UNet activations — required patching two hardcoded `x2` multipliers in
`generate()`); `softmax-xformers`/`vanilla-xformers` config entries swapped to their SDP-native
equivalents (no xformers wheel exists for this torch/Python combination); and UNet+conditioner
offloaded to CPU before VAE decode, with decode itself chunked to 5 frames at a time (the decoder
alone needs >6GiB otherwise). Exact command and full memory ladder in
`tools/m2svid_test/PROBE.md`.

**Resolution x frame-count envelope** (mapped 2026-08-08, same 8GB card): no fixed resolution
ceiling — it's a tradeoff against ~4.6GiB of fixed weights plus decode overhead:

| Resolution | frames | decode_chunk | Result | Peak (allocated/reserved) |
|---|---|---|---|---|
| 512x512 | 25 | 5 | OK (baseline) | 6.70 / 6.89 GiB |
| 640x640 | 13 | 3 | OK | 6.31 / 6.48 GiB |
| 768x768 | 12 | 2 | OK, at the limit | 6.86 / 7.07 GiB |
| 768x768 | 9 | 2 | OK | 6.31 / 6.46 GiB |
| 1024x1024 | 5 | 1 | OK | 6.41 / 6.72 GiB |
| 1152x1152 | 5 | 1 | OK, at the limit | 6.88 / 7.10 GiB |
| 1280x1280 | 3 | 1 | OK, at the limit | 7.07 / 7.11 GiB |
| 1408x1408 | 3 | 1 | OOM | needed 484MiB more |

With `decode_chunk` tuned down (1-3 frames) and very few frames per pass, the card stretches up to
~1280x1280 (at only 3 frames), but for a production-usable batch (10-13 frames) the real ceiling is
768x768 (12 frames, right at the limit) — 640x640x13 or 768x768x9-11 are the safer picks. This
still doesn't resolve the tiling question: real source material is >=2048px wide per eye, well
beyond any point in this table even in the best case — spatial tiling is still required.

**Own-content test (2026-08-08):** using the validated 640x640x13 point on a real 13-frame
`leblon.mp4` clip, compared against the pipeline's own `--fill directional` output.
Cross-chunk-decode microseams (a suspected issue from chunked decoding) were checked with
frame-to-frame MAD across the whole frame and **ruled out** — no spikes at chunk boundaries
(frames 3, 6, 9, 12). But disocclusion-zone jitter (frame-to-frame MAD in the occlusion mask
region, a rough RGB proxy, not the project's real `depth_jitter.py` metric) came out **23.7%
worse** with M2SVid, not better — concentrated in the first 4 frames of strong camera motion (44%
worse there) and roughly tied in stable motion (+4.4%, within noise). Hypothesis: with only one
diffusion step, M2SVid seems to handle large disocclusions worse than directional fill's
deterministic background copy; in normal motion they're about even. This is a rough measurement on
a single 13-frame clip, not a verdict — but it repeats the pattern already seen with oVDA: no
candidate so far has been an unqualified upgrade. **M2SVid is still unverified in a headset** (the
headset was broken — a hardware fault, unrelated to this project — at the time this was tested; see
[docs/known-issues.md](docs/known-issues.md)).
