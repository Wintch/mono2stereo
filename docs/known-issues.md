# Known issues and pending items

## Fixed 2026-12-30: input and output cases that failed or came out wrong

Found while testing on a machine without a usable NVIDIA GPU. Most are covered by
`tests/test_stereo3d.py`.

- **No NVENC, no output.** The encoder was always NVENC, so `--cpu` and machines without an NVIDIA
  GPU processed every frame and then failed. `--encoder auto` now encodes one test frame and falls
  back to x264/x265.
- **Rotated phone videos came out scrambled.** The size was taken from the stored picture, but
  `ffmpeg` applies the rotation tag while decoding, so width and height were swapped.
- **Colors shifted.** The output was BT.601 without a tag, which players show as BT.709 at HD sizes.
  It is now BT.709 and tagged.
- **Several video streams:** `ffmpeg` could decode a different one than the one measured. Always the
  first one now.
- **Non-square pixels** (DVD and some broadcast sources) came out squeezed.
- **`--frames N`** kept the audio of the whole clip.
- **Odd widths or heights** (also an odd `--vr-size`) could not be encoded; they are now rounded down to even.
- **A damaged input** ended the conversion early without a word; the decoder's errors are now shown.
- **`-o some/new/folder/file.mp4`** failed if the folder did not exist, which included the `out/` of
  the README example in a fresh clone.
- **Audio the MP4 container cannot hold** made the last step fail after the whole conversion; it is
  now converted to AAC.
- **`setup.sh` stopped without a message** when `nvidia-smi` was installed but could not reach the
  driver; it now installs the CPU version and says so.
- **`setup.sh` accepted Python 3.9 and 3.10**, where the pinned `numpy` cannot be installed.

## Fixed: vertical "rolling" artifact baked into output when using `--width`

**Symptom:** with `--width` set to a value where the source aspect ratio doesn't divide evenly, the
output video showed a vertical rolling/scrolling artifact — the image appearing to scroll upward
continuously, like an old CRT with a bad vertical-hold setting, worse over time.

**Root cause** (`stereo3d.py`, `frame_reader`): when `--width` rescales the input, the ffmpeg
filter used `scale={width}:-2`, letting ffmpeg compute the output height with its own rounding —
which doesn't always match the height `frame_reader` independently calculates
(`round(h * scale_w / w) // 2 * 2`) to know how many bytes to read per frame from the raw pipe.
Measured example: `720x1280 -> --width 480` had Python predicting height 852 while ffmpeg actually
produced 854 — 2 extra rows per frame. Since the raw-pipe read size is fixed
(`width * height * 3` bytes), that 2-row mismatch shifts the frame boundary a little more on every
read, and the accumulated drift shows up as the image rolling vertically. This was confirmed with
`ffplay` completely outside any VR/OpenXR stack, ruling out the player entirely — the artifact was
baked into the file itself by the converter, not introduced by playback.

**Fix, applied:** the ffmpeg filter now uses an explicit `scale={ow}:{oh}`, with both dimensions
computed in Python using the same formula `frame_reader` already uses for its own buffer-size
calculation — so the two are guaranteed to agree.

**Scope:** only conversions using an explicit `--width` where the aspect ratio doesn't divide
evenly are affected (not all of them — e.g. 3840x2160 -> 2048 gives 1152 either way, exactly, so
that particular combination was never affected). Conversions at native resolution (no `--width`)
never had this bug.

## Investigated and resolved: player loop-restart bug (a two-bug report)

Originally reported as a single bug — a companion 360/VR180 player (`hello_xr`, in the separate
`reverb-g2` project) appeared to speed up to ~3x and develop a vertical rolling artifact after
looping a short clip once. Root-causing it revealed **two unrelated bugs, one on each side of the
pipeline.**

### The ~3x speedup: a real player bug, already fixed (not in this repo)

Traced to `DecodeLoop()` in the player's `video360.cpp`: on loop restart, `loopOffset = lastPts +
frameDuration` was an *assignment*, not an accumulation. Since `lastPts` is always the raw,
0-based timestamp of the freshly re-read file, every loop after the second reused the same
timestamp window as loop 2 — which by then was already "in the past" relative to the real clock. Frames
born with an already-past timestamp get discarded by the player in cascade, faster and faster.
Fixed by accumulating the offset (`loopOffset += ...`) instead of reassigning it. This fix lives in
the `reverb-g2` project's patch set, not in this repository — there is nothing to merge here for
this part.

### The vertical rolling: NOT a player bug — traced to this project, and it's the artifact above

The rolling artifact persisted even after the player-side speedup fix. Systematically ruled out the
player's rendering path: texture upload is fully synchronous (no race possible), forcing software
decode instead of NVDEC changed nothing, and — the decisive test — the exact same file replayed in
`ffplay`, completely outside the VR/OpenXR/Vulkan stack, showed the identical rolling. A fully
independent player reproducing the identical artifact rules out the playback side by construction:
the defect is baked into the file this project produces. This is the same bug documented above
("Fixed: vertical rolling artifact...") and has since been fixed in `stereo3d.py`.

## Design decision, not a bug: `--vr-size 2160` for 4K+ VR180 sources

Confirmed working: passing `--vr-size 2160` instead of the default `1920` for `--format vr180`
from 4K+ sources decodes correctly via NVDEC (through HEVC — `open_writer()` already picks the
codec based on output width) and matches the HP Reverb G2 panel resolution exactly. This is a
**recommendation, not a new default** — it's passed manually per-conversion where it applies,
rather than changed in code. See [docs/gpu-and-performance.md](gpu-and-performance.md) for
the related note on NVDEC's 4096px width ceiling (tested, and doesn't matter in practice — the
player falls back to software decode silently and keeps up fine on typical source bitrates; only a
much heavier source might actually need to stay under 4096px for decode headroom).

## Not yet done: embedded stereo/spherical metadata on SBS outputs

See [docs/format-comparison.md](format-comparison.md#the-missing-piece-no-embedded-stereospherical-metadata) —
outputs currently carry no embedded projection metadata, which forces players to guess from
filename and aspect ratio. The tooling to fix this (`tools/spatial-media/`) is already vendored and
has been used for VR180 outputs; it has not yet been applied to flat SBS outputs.

## Not yet done: M2SVid in-headset verification and real-content tiling

See [docs/depth-model-comparison.md](depth-model-comparison.md#m2svid-generative-disocclusion-fill) —
M2SVid fits in 8GB of VRAM and has a rough own-content quality test, but has not been evaluated in
a headset, and its 512x512-trained, 25-frame-per-pass architecture still needs a real tiling/
stitching implementation before it can process the project's actual >=2048px-per-eye source
material (the upstream repo documents no such implementation).
