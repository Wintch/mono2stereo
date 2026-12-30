# Output format: flat SBS vs VR180

## The verdict (2026-08-26): flat SBS wins for flat/cinematic source

**A real, blind A/B in the headset** (HP Reverb G2, Linux + Monado, the in-house 360/VR180 player
from the companion `reverb-g2` project). The wearer judged two encodes without being told which
was which, then the mapping was revealed.

**Test:** a flat, cinematic, natively 16:9 clip (Tron Legacy), converted into three packings from
the same source:

| file | full resolution | per-eye | packing |
|---|---|---|---|
| flat SBS | 4096x1152 | **2048x1152** (16:9) | flat side-by-side |
| VR180 half-equirect | 3840x1920 | 1920x1920 (1:1) | VR180 |
| flat SBS, portrait per-eye | 3840x2160 | 1920x2160 (**portrait**) | flat side-by-side, wrong aspect |

The portrait-per-eye file was rejected immediately by the wearer ("stretched vertically") — see
**The portrait-per-eye trap** below; this is a packing bug, not a quality issue. The real blind A/B
was between the two correctly-packed files (landscape SBS vs. VR180), random order, hidden mapping.

**Result: the flat SBS encode was clearly preferred**, unprompted, on two axes:

- **Resolution/sharpness**: "looks better, especially resolution." VR180 looked softer, with
  visible banding on gradients, described as compression artifacts.
- **No geometric deformation**: "no deformation." VR180 visibly curved the flat cinematic frame.

### Why

- **Effective resolution.** Flat SBS puts 2048 horizontal pixels per eye into a bounded flat
  screen, so every pixel lands within a small field of view — sharp. VR180 spreads 1920 pixels per
  eye across a full 180-degree hemisphere, so the *angular* resolution (pixels per degree) is far
  lower — soft, and that softness reads as banding/compression even at the same bitrate.
- **Geometry.** Flat cinematic content was framed for a flat rectangle. Flat SBS shows it 1:1.
  VR180 maps that same flat frame onto a hemisphere, which curves and warps content that was never
  shot for 180 degrees.

### Takeaway

- **For flat/cinematic source (the common case — an ordinary 2D video converted to 3D), emit flat
  SBS with a ~16:9 per-eye aspect** — e.g. `--format sbs --width 2048` (giving 4096x1152, 2048x1152
  per eye) or `--width 1920` (3840x1080, 1920x1080 per eye). This is the format to ship.
- **Reserve `--format vr180` for material actually captured with a real 180-degree/fisheye
  camera.** Converting flat footage into VR180 trades away sharpness and correct geometry for a
  dome the content wasn't shot for, and it lost this blind test decisively.
- **Higher per-eye resolution alone doesn't explain the gap** — the VR180 encode wasn't lower total
  resolution, it just spent its pixels covering 180 degrees of dome instead of a bounded screen.
  The packing/projection choice is the bigger lever.

This is consistent with an earlier, less rigorous observation from 2026-08-04/05 on different
content: `short_sbs.mp4` outperformed the equivalent VR180 encode because VR180 wastes ~81% of its
per-eye canvas as black padding once a rectilinear frame is projected at a realistic assumed FOV
(e.g. `--vr-fov 65` leaves useful content at roughly 694x1036 out of a 1920x1920 canvas). The
2026-08-26 test is the first time this was confirmed as a real, blind, in-headset A/B rather than a
one-sided viewing.

## The portrait-per-eye trap

The rejected file above was flat SBS but packed 3840x2160 -> 1920x2160 per eye (portrait, taller
than wide). Format auto-detection in the player keys off per-eye aspect ratio; a portrait per-eye
falls outside the expected "flat" window and gets draped onto a VR180/360 sphere instead, which
looks stretched vertically. **Never emit a portrait per-eye packing** — keep per-eye landscape,
~16:9. This is purely a packing choice (which `--width` you pick, and whether it still divides
into a landscape per-eye once packed) — it doesn't need a code change in `stereo3d.py`, just
picking `--width`/format combinations that keep each eye wider than tall.

A related, separate detection trap exists even for correctly-packed flat SBS: with no embedded
metadata, some players fall back to guessing the projection from the per-eye aspect ratio alone,
and a per-eye ratio close to VR180's expected ~1:1-ish window can get misread as "VR180
half-equirect" even though the packing itself is fine — it doesn't look broken, just subtly wrong
(a flat video wrapped onto a hemisphere). Forcing an explicit flat/SBS mode in the player sidesteps
this; see the metadata gap below for the fix on the file-format side.

## The missing piece: no embedded stereo/spherical metadata

None of this project's outputs currently carry embedded stereo or spherical-video metadata —
verified with `ffprobe` and `exiftool`: zero `side_data`/`st3d`/`sv3d`/Spherical tags on any `dav2`
output. Players have to guess the projection from filename and aspect ratio alone.

The repo already vendors Google's [spatial-media](https://github.com/google/spatial-media) tool
(`tools/spatial-media/`), which *can* inject this metadata, and it has been used successfully for
`--format vr180` outputs:

```bash
PYTHONPATH=tools/spatial-media .venv/bin/python -m spatialmedia \
  -i -s left-right -p equirectangular -b "0:0:1073741824:1073741824" --v2 \
  input.mp4 output.mp4
```

(`bounds` are `top:bottom:left:right` as 0.32 fixed-point integers — `1073741824` = 0.25, meaning
"crop a quarter off each side of a 360-degree panorama, keeping the center 180 degrees." Verify
with `PYTHONPATH=tools/spatial-media .venv/bin/python -m spatialmedia output.mp4` (no `-i`): it should report `Stereo Mode: 2` and those
bounds.) Note the strict VR180 camera spec calls for a *mesh* projection, not equirectangular —
this uses the equirect+bounds convention instead, which is what YouTube and headset players accept
in practice.

**This has not yet been done for flat SBS outputs.** Injecting `Stereo3D=Left-Right` (flat, not
spherical) metadata into every SBS output — using the same vendored tool — would let the player,
YouTube, and any other spec-compliant VR player identify the projection correctly without any
filename/aspect-ratio guessing, and would remove the portrait-per-eye ambiguity described above.
This is a known pending improvement, not yet implemented.
