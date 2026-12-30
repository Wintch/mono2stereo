#!/usr/bin/env python3
"""
stereo3d.py - Converts a monocular 2D video into a stereoscopic one.

Pipeline:
  1. Decode the video with ffmpeg.
  2. Estimate inverse depth per frame with Depth Anything V2.
  3. Normalize with temporally-smoothed percentiles (kills flicker).
  4. Synthesize the stereo pair via DIBR: forward warp with a z-buffer + hole fill.
  5. Re-encode with ffmpeg, carrying over the original audio.

Output formats: sbs, sbs-half, tb, anaglyph, vr180.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch


# --------------------------------------------------------------------------
# Video I/O
# --------------------------------------------------------------------------

def stream_info(path):
    """What ffprobe says about the first video stream and about the file."""
    out = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout)
    if not out.get("streams"):
        sys.exit(f"no video in {path}")
    return out["streams"][0], out["format"]


def probe(path):
    """
    Returns (width, height, fps, n_frames) of the first video stream.

    Width and height are the ones the picture is meant to be shown at, not the
    stored ones: some sources have non-square pixels, and a phone video is often
    stored sideways with a rotation tag, which ffmpeg applies while decoding.
    """
    st, fmt = stream_info(path)
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    n = int(st.get("nb_frames") or 0)
    if not n:  # some containers don't include it; derive it from the duration
        dur = float(fmt.get("duration", 0))
        n = int(dur * fps)
    w, h = int(st["width"]), int(st["height"])
    sar_w, _, sar_h = st.get("sample_aspect_ratio", "1:1").partition(":")
    if int(sar_w) and int(sar_h):
        w = int(round(w * int(sar_w) / int(sar_h)))
    rotation = next((sd["rotation"] for sd in st.get("side_data_list", [])
                     if "rotation" in sd), 0)
    if round(float(rotation)) % 180 == 90:
        w, h = h, w
    return w, h, fps, n


def output_size(w, h, scale_w=None):
    """Size the frames are processed at: scaled to scale_w if given, always even
    (yuv420p, which every output uses, cannot store an odd width or height)."""
    if scale_w and scale_w != w:
        w, h = scale_w, int(round(h * scale_w / w))
    return max(w // 2 * 2, 2), max(h // 2 * 2, 2)


def input_matrix(st):
    """YUV matrix to decode with. Untagged video follows the convention players
    use: BT.709 for HD, BT.601 below. ffmpeg would take BT.601 for all of it."""
    known = {"bt709": "bt709", "bt2020nc": "bt2020", "bt2020c": "bt2020",
             "smpte170m": "bt601", "bt470bg": "bt601"}
    hd = max(int(st["width"]), int(st["height"])) >= 1280
    return known.get(st.get("color_space"), "bt709" if hd else "bt601")


def frame_reader(path, w, h, scale_w=None):
    """Iterates BGR uint8 frames, optionally rescaled to scale_w wide.

    We pass the scaled height explicitly to the filter (scale=W:H), not via
    'scale=W:-2'. -2 leaves the rounding to ffmpeg, and its formula doesn't
    always match ours (round(h*w_new/w)//2*2): on aspect ratios that don't
    divide evenly they can differ by a couple of rows (measured: 720x1280->480
    gives 852 here vs. 854 from ffmpeg). That mismatch desyncs every raw-pipe
    read from the actual frame size ffmpeg produces, and the drift accumulates
    frame after frame -- it shows up as the image "rolling" vertically, worse
    and worse, baked into the output file. Forcing the exact height removes the
    ambiguity: ffmpeg scales to what we ask, no guessing.
    """
    ow, oh = output_size(w, h, scale_w)
    matrix = input_matrix(stream_info(path)[0])
    nbytes = ow * oh * 3
    # A file and not a pipe: nobody reads it until the end, and a full pipe would
    # block the decoder.
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
             "-vf", f"scale={ow}:{oh}:in_color_matrix={matrix}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            stdout=subprocess.PIPE, stderr=err, bufsize=10**8)
        try:
            while True:
                buf = p.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break
                # bytearray so the array comes out writable (frombuffer gives read-only)
                yield np.frombuffer(bytearray(buf), np.uint8).reshape(oh, ow, 3)
            p.wait()
            err.seek(0)
            msg = err.read().decode(errors="replace").strip()
            if p.returncode or msg:
                print(f"\n[!] ffmpeg reported errors while decoding {path}; the output "
                      f"may be incomplete:\n{msg[-500:]}", file=sys.stderr)
        finally:
            # cutting short (--frames) makes the decoder receive SIGPIPE; we kill
            # it ourselves, and its complaints about that are not shown
            if p.poll() is None:
                p.terminate()
            p.stdout.close()
            p.wait()


def nvenc_works(codec):
    """Encodes one small frame. ffmpeg lists NVENC even on machines that have no
    NVIDIA GPU, so the only reliable check is to use it."""
    return subprocess.run(
        ["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", "color=s=640x360:d=0.04",
         "-frames:v", "1", "-pix_fmt", "yuv420p", "-c:v", codec, "-f", "null", "-"],
        stdin=subprocess.DEVNULL).returncode == 0


def encoder_args(w, crf, encoder="auto"):
    """ffmpeg video options: NVENC if it works on this machine, else the CPU
    encoder. H.264 up to 4096 px wide (the NVENC limit), HEVC above."""
    hevc = w > 4096
    nvenc = "hevc_nvenc" if hevc else "h264_nvenc"
    if encoder == "nvenc" or (encoder == "auto" and nvenc_works(nvenc)):
        return ["-c:v", nvenc, "-preset", "p5", "-rc", "vbr", "-cq", str(crf)]
    return ["-c:v", "libx265" if hevc else "libx264", "-preset", "medium", "-crf", str(crf)]


def open_writer(out_path, w, h, fps, crf, encoder="auto"):
    """
    Opens an ffmpeg process that consumes raw BGR video over stdin and encodes
    ONLY video (no audio, no second input). Audio is attached afterwards by
    mux_audio().

    Why separate: an ffmpeg process with two inputs (the slow frame pipe + the
    original file for audio) plus '-shortest' accumulates RAM without bound
    while the frame producer is slower than the encoder's consumption --
    confirmed with a controlled experiment (standalone tools, 2026-08-06): at
    1280x720 with audio+shortest it stayed at ~300MB of working set even in a
    40s test; in production at 4K this reached 6-9GB of RSS and OOM-killed the
    system, both with libx264 (medium and fast) and with NVENC. Without the
    second input or -shortest, the same test stayed stable at ~47MB. The exact
    cause seems to be how ffmpeg interleaves/buffers packets from two inputs
    with internal backpressure; separating out the audio mux avoids it
    entirely, and the final remux with -c copy is nearly instant anyway.
    """
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
           "-i", "-",
           # Untagged video is a guess for the player: always write tagged BT.709.
           "-vf", "scale=out_color_matrix=bt709:out_range=tv",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv",
           *encoder_args(w, crf, encoder),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(out_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10**8)


def mux_audio(video_path, src_path, out_path, seconds=None):
    """Attaches src_path's audio (if any) to the already-encoded video with
    -c copy (remux, no re-encoding -- fast). If src_path has no audio, the
    result is identical to the input video. Audio that the output container
    cannot hold as it is gets converted to AAC. 'seconds' cuts the audio of a
    partial conversion (--frames) to the length of the video."""
    def cmd(*audio):
        return ["ffmpeg", "-y", "-v", "error",
                "-i", str(video_path), "-i", str(src_path),
                "-map", "0:v", "-map", "1:a?", "-c", "copy", *audio,
                *(["-t", f"{seconds:.3f}"] if seconds else []),
                "-movflags", "+faststart", str(out_path)]
    first = subprocess.run(cmd(), capture_output=True, text=True)
    if first.returncode:
        print("[!] the audio cannot be copied as it is, converting it to AAC", file=sys.stderr)
        if subprocess.run(cmd("-c:a", "aac", "-b:a", "256k")).returncode:
            sys.exit(f"could not attach the audio:\n{first.stderr.strip()[-500:]}\n"
                     f"the converted video, without audio, is in {video_path}")


# --------------------------------------------------------------------------
# Depth
# --------------------------------------------------------------------------

class DepthEstimator:
    """Depth Anything V2. Returns INVERSE depth (higher = closer)."""

    SIZES = {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "base": "depth-anything/Depth-Anything-V2-Base-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
    }
    # Pinned Hugging Face commits: a hub download always fetches exactly these weights,
    # never whatever the repo's main branch points to later. Update deliberately.
    REVISIONS = {
        "depth-anything/Depth-Anything-V2-Small-hf": "5426e4f0f36572d16453bbda7a8389317b1bef99",
        "depth-anything/Depth-Anything-V2-Base-hf": "b1958afc87fb45a9e3746cb387596094de553ed8",
        "depth-anything/Depth-Anything-V2-Large-hf": "7581137eff8d4e94f6e796d3baea0e9fa79b22d2",
    }

    @classmethod
    def resolve(cls, size, model_path=None):
        """Prefers local weights; falls back to the Hugging Face repo if absent."""
        if model_path:
            return str(model_path)
        local = Path(__file__).parent / "models" / cls.SIZES[size].split("/")[-1]
        if (local / "config.json").exists():
            return str(local)
        return cls.SIZES[size]

    def __init__(self, size="base", device="cuda", fp16=True, model_path=None):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        repo = self.resolve(size, model_path)
        self.device = device
        self.dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
        rev = self.REVISIONS.get(repo)  # None for local weights
        self.proc = AutoImageProcessor.from_pretrained(repo, revision=rev)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            repo, revision=rev, torch_dtype=self.dtype).to(device).eval()

    @torch.inference_mode()
    def forward_tensor(self, bgr):
        """Same as __call__, but stays on GPU (float32 HxW). Used by the
        production pipeline in stereo3d.py to avoid bringing depth down to CPU
        before normalizing it and computing disparity (see
        DepthNormalizer.call_tensor and make_stereo_from_tensor)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # device=self.device: this DPTImageProcessor (transformers >= torchvision
        # backend) uploads the tensor before resize/rescale/normalize, so all
        # three run on GPU instead of CPU (docs/gpu-and-performance.md).
        inp = self.proc(images=rgb, return_tensors="pt", device=self.device)
        px = inp["pixel_values"].to(self.device, self.dtype)
        pred = self.model(pixel_values=px).predicted_depth  # (1, h, w)
        pred = torch.nn.functional.interpolate(
            pred[:, None].float(), size=bgr.shape[:2],
            mode="bicubic", align_corners=False)[0, 0]
        return pred

    def __call__(self, bgr):
        """bgr uint8 HxWx3 -> float32 HxW inverse depth, on CPU/numpy.
        Stable interface: used by several tools/ scripts."""
        return self.forward_tensor(bgr).cpu().numpy()


class DepthNormalizer:
    """
    Depth Anything is scale-invariant: each frame comes out with its own
    range, which produces flicker when normalizing frame by frame. We smooth
    the percentiles (not the map) with an EMA: stabilizes without introducing
    ghosting.
    """

    def __init__(self, alpha=0.1, lo_pct=1.0, hi_pct=99.0):
        self.alpha, self.lo_pct, self.hi_pct = alpha, lo_pct, hi_pct
        self.lo = self.hi = None

    def __call__(self, d):
        lo = float(np.percentile(d, self.lo_pct))
        hi = float(np.percentile(d, self.hi_pct))
        self._update_ema(lo, hi)
        rng = max(self.hi - self.lo, 1e-6)
        return np.clip((d - self.lo) / rng, 0.0, 1.0).astype(np.float32)

    def _update_ema(self, lo, hi):
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            a = self.alpha
            self.lo = (1 - a) * self.lo + a * lo
            self.hi = (1 - a) * self.hi + a * hi

    def call_tensor(self, d_t):
        """Same as __call__, but d_t is a GPU tensor and the percentile is
        computed there (over 1 in every 16 pixels: enough to stabilize, and
        avoids torch.quantile's limit on large tensors). Returns a GPU tensor."""
        sample = d_t.reshape(-1)[::16]
        lo = torch.quantile(sample, self.lo_pct / 100.0).item()
        hi = torch.quantile(sample, self.hi_pct / 100.0).item()
        self._update_ema(lo, hi)
        rng = max(self.hi - self.lo, 1e-6)
        return ((d_t - self.lo) / rng).clamp(0.0, 1.0)


# --------------------------------------------------------------------------
# Stereo synthesis (DIBR)
# --------------------------------------------------------------------------

def warp_eye(img_t, disp_t, sign, depth_t):
    """
    Forward warp of one view. Resolves occlusions with a z-buffer: when two
    sources land on the same destination, the closer one wins.

    img_t   (H,W,3) float32 on GPU
    disp_t  (H,W)   pixel displacement (unsigned magnitude)
    sign    +1 for the left eye, -1 for the right
    depth_t (H,W)   normalized depth, 1 = closest

    Returns (warped_image, hole_mask).
    """
    H, W, _ = img_t.shape
    dev = img_t.device

    xs = torch.arange(W, device=dev).view(1, W).expand(H, W)
    ys = torch.arange(H, device=dev).view(H, 1).expand(H, W)

    tgt = torch.round(xs.float() + sign * disp_t).long()
    valid = (tgt >= 0) & (tgt < W)
    tgt = tgt.clamp(0, W - 1)

    flat = (ys * W + tgt).reshape(-1)
    d = depth_t.reshape(-1)
    v = valid.reshape(-1)

    # z-buffer: max depth (= closest) that reaches each destination
    zbuf = torch.full((H * W,), -1.0, device=dev)
    zbuf.scatter_reduce_(0, flat[v], d[v], reduce="amax", include_self=True)

    # only writes the source that won the z-buffer at its destination
    wins = v & (d >= zbuf.gather(0, flat) - 1e-6)

    out = torch.zeros((H * W, 3), device=dev)
    filled = torch.zeros((H * W,), dtype=torch.bool, device=dev)
    out[flat[wins]] = img_t.reshape(-1, 3)[wins]
    filled[flat[wins]] = True

    return out.reshape(H, W, 3), (~filled).reshape(H, W)


def fill_holes(img, hole):
    """
    Fills the disocclusions. Inpainting works well on already-small holes
    thanks to the blur.

    This is the original implementation and stays around as a baseline: used
    by tools/profile_pipeline.py and available via --fill telea. Production uses
    fill_holes_directional instead, which is more correct and ~300x cheaper;
    see the explanation there.
    """
    if not hole.any():
        return img
    m = (hole.astype(np.uint8)) * 255
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA)


def _sweep_from_left(img_t, valid):
    """
    For each pixel, copies the last valid one to its left (or itself, if
    already valid). It's a cummax over the column index: one pass, no loops.

    Returns (image, reached); 'reached' is False where there was no valid
    pixel to the left at all, i.e. against the frame's edge.
    """
    H, W, _ = img_t.shape
    idx = torch.arange(W, device=img_t.device).view(1, W).expand(H, W)
    src = torch.where(valid, idx, torch.full_like(idx, -1))
    src, _ = torch.cummax(src, dim=1)
    reached = src >= 0
    src = src.clamp(min=0).unsqueeze(-1).expand(H, W, 3)
    return torch.gather(img_t, 1, src), reached


def fill_holes_directional(img_t, hole_t, sign):
    """
    Fills disocclusions by copying the background, without diffusing from the
    foreground object. Entirely on GPU, on the tensor warp_eye already
    returned.

    Why inpainting isn't enough: when warping the eye with sign 's', the
    foreground shifts towards 's' and uncovers background on the opposite
    side. That means the hole is NOT random image damage -- it has background
    on one side and subject on the other, always the same ones. Telea diffuses
    from the entire hole boundary, so it drags the subject's color into a
    region that's geometrically background: that's the halo that looks like
    "rain" stuck to the edges (confirmed in the headset on 2026-08-05).
    Sweeping from the background side copies what actually belongs there, and
    also avoids the round trip to CPU.
    """
    if not bool(hole_t.any()):
        return img_t

    valid = ~hole_t
    # Mirror the right eye to have a single case: fill from the left.
    if sign < 0:
        img_t, valid = torch.flip(img_t, [1]), torch.flip(valid, [1])

    out, reached = _sweep_from_left(img_t, valid)

    # Against the frame edge there's no background on that side (those pixels
    # fell outside the original image). Only for those we sweep the other way:
    # it's the one case with no geometrically correct choice.
    if not bool(reached.all()):
        back, _ = _sweep_from_left(torch.flip(out, [1]), torch.flip(reached, [1]))
        out = torch.where(reached.unsqueeze(-1), out, torch.flip(back, [1]))

    return torch.flip(out, [1]) if sign < 0 else out


def _synth_eyes(img_t, disp_t, sgn_t, depth_t, device, fill):
    """Warp + fill for both eyes, with everything already on GPU tensors.
    Shared by make_stereo (numpy input) and make_stereo_from_tensor (GPU
    input)."""
    eyes = []
    for s in (+1.0, -1.0):
        out_t, hole_t = warp_eye(img_t, disp_t * sgn_t, s, depth_t)
        if fill == "telea":
            out = out_t.clamp(0, 255).byte().cpu().numpy()
            eyes.append(fill_holes(out, hole_t.cpu().numpy()))
        else:
            out_t = fill_holes_directional(out_t, hole_t, s)
            eyes.append(out_t.clamp(0, 255).byte().cpu().numpy())
    return eyes  # [left, right]


def make_stereo(bgr, dn, max_disp, convergence, blur_sigma, device,
                fill="directional"):
    """
    dn: normalized depth 0..1 (1 = closest), numpy.

    Geometric disparity: x_left - x_right = f*b/Z, i.e. it grows with
    closeness. Subtracting 'convergence' fixes the screen plane (zero
    disparity) at that depth: what's closest pops toward the viewer, what's
    farthest sinks back.

    Stable interface (numpy end to end): used by several tools/ scripts
    (cmp_gt, cmp_vr180, ovda_test). The production pipeline in stereo3d.py
    uses make_stereo_from_tensor, which does the same computation without
    bringing anything down to CPU ahead of time.
    """
    half = 0.5 * max_disp * (dn - convergence)

    # Smoothing the disparity shrinks disocclusions a lot. It's the pipeline's
    # biggest quality trade-off; costs a bit of geometric sharpness.
    if blur_sigma > 0:
        half = cv2.GaussianBlur(half, (0, 0),
                                sigmaX=blur_sigma, sigmaY=blur_sigma * 0.5)

    img_t = torch.from_numpy(np.ascontiguousarray(bgr).copy()).float().to(device)
    disp_t = torch.from_numpy(np.abs(half)).to(device)
    sgn_t = torch.from_numpy(np.sign(half)).to(device)
    depth_t = torch.from_numpy(dn).to(device)

    return _synth_eyes(img_t, disp_t, sgn_t, depth_t, device, fill)


def _gaussian_kernel1d(sigma, device):
    radius = max(1, int(round(sigma * 3)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-(x * x) / (2 * sigma * sigma))
    return k / k.sum()


def gaussian_blur_gpu(x_t, sigma_x, sigma_y):
    """Separable blur on GPU, equivalent to cv2.GaussianBlur(ksize=(0,0)).
    x_t: (H,W) float32. Reflected padding, same as OpenCV's default."""
    if sigma_x <= 0:
        return x_t
    kx = _gaussian_kernel1d(sigma_x, x_t.device)
    ky = _gaussian_kernel1d(sigma_y, x_t.device)
    x = x_t[None, None]
    px = kx.numel() // 2
    x = torch.nn.functional.pad(x, (px, px, 0, 0), mode="reflect")
    x = torch.nn.functional.conv2d(x, kx.view(1, 1, 1, -1))
    py = ky.numel() // 2
    x = torch.nn.functional.pad(x, (0, 0, py, py), mode="reflect")
    x = torch.nn.functional.conv2d(x, ky.view(1, 1, -1, 1))
    return x[0, 0]


def make_stereo_from_tensor(bgr, dn_t, max_disp, convergence, blur_sigma, device,
                            fill="directional"):
    """Same as make_stereo, but dn_t is already a GPU tensor (from
    DepthNormalizer.call_tensor): disparity and blur are computed on GPU and
    only bgr is uploaded to the card (docs/gpu-and-performance.md)."""
    half_t = 0.5 * max_disp * (dn_t - convergence)
    if blur_sigma > 0:
        half_t = gaussian_blur_gpu(half_t, blur_sigma, blur_sigma * 0.5)

    img_t = torch.from_numpy(np.ascontiguousarray(bgr).copy()).float().to(device)
    disp_t = half_t.abs()
    sgn_t = half_t.sign()

    return _synth_eyes(img_t, disp_t, sgn_t, dn_t, device, fill)


# --------------------------------------------------------------------------
# Packing
# --------------------------------------------------------------------------

def build_vr180_maps(w, h, out_size, hfov_deg):
    """
    Projects the rectilinear frame onto a 180x180 equirectangular canvas.
    The flat video ends up as a floating screen inside the headset.
    """
    u = (np.arange(out_size) + 0.5) / out_size
    v = (np.arange(out_size) + 0.5) / out_size
    lon = (u - 0.5) * np.pi          # -90..90 degrees
    lat = (0.5 - v) * np.pi          # -90..90 degrees
    lon, lat = np.meshgrid(lon, lat)

    x = np.cos(lat) * np.sin(lon)
    y = np.sin(lat)
    z = np.cos(lat) * np.cos(lon)

    f = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = (w / 2.0) + f * x / z
        my = (h / 2.0) - f * y / z
    behind = z <= 1e-6
    mx[behind] = -1
    my[behind] = -1
    return mx.astype(np.float32), my.astype(np.float32)


def pack(left, right, fmt, vr_maps=None):
    """Combines the two views into the output frame."""
    h, w = left.shape[:2]
    if fmt == "sbs":
        return np.hstack([left, right])
    if fmt == "sbs-half":
        hw = w // 2
        return np.hstack([cv2.resize(left, (hw, h)), cv2.resize(right, (hw, h))])
    if fmt == "tb":
        hh = h // 2
        return np.vstack([cv2.resize(left, (w, hh)), cv2.resize(right, (w, hh))])
    if fmt == "anaglyph":
        # simplified red-cyan Dubois: R from the left eye, G/B from the right
        out = right.copy()
        out[:, :, 2] = left[:, :, 2]
        return out
    if fmt == "vr180":
        mx, my = vr_maps
        el = cv2.remap(left, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        er = cv2.remap(right, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        return np.hstack([el, er])
    raise ValueError(f"unknown format: {fmt}")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Converts a 2D video into stereoscopic 3D / VR180.")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--format", default="sbs-half",
                    choices=["sbs", "sbs-half", "tb", "anaglyph", "vr180"])
    ap.add_argument("--model", default="base",
                    choices=["small", "base", "large", "ovda-c16", "ovda-c8"])
    ap.add_argument("--model-path", default=None,
                    help="path to local weights (defaults to ./models/, "
                         "downloads from Hugging Face otherwise)")
    ap.add_argument("--width", type=int, default=None,
                    help="rescale the input width (lowers VRAM and speeds things up)")
    ap.add_argument("--max-disp", type=float, default=0.022,
                    help="max disparity as a fraction of width (0.015-0.035)")
    ap.add_argument("--convergence", type=float, default=0.4,
                    help="0=everything pops out of the screen, 1=everything sinks in")
    ap.add_argument("--disp-blur", type=float, default=None,
                    help="disparity smoothing sigma in px (default: width*0.006)")
    ap.add_argument("--depth-ema", type=float, default=0.1,
                    help="temporal smoothing of normalization (lower = more stable)")
    ap.add_argument("--fill", default="directional", choices=["directional", "telea"],
                    help="disocclusion fill: directional (GPU, copies the background) "
                         "or telea (cv2.inpaint, the original: slower and leaves a halo)")
    ap.add_argument("--vr-size", type=int, default=1920, help="per-eye side length in vr180")
    ap.add_argument("--vr-fov", type=float, default=65.0, help="assumed horizontal FOV")
    ap.add_argument("--crf", type=int, default=18, help="quality: lower = better and larger")
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "cpu"],
                    help="video encoder: auto uses NVENC if it works, else libx264/libx265")
    ap.add_argument("--frames", type=int, default=0, help="only N frames (test)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"does not exist: {args.input}")

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("[!] no CUDA, using CPU (this will be slow)", file=sys.stderr)

    w0, h0, fps, n0 = probe(args.input)
    w, h = output_size(w0, h0, args.width)
    args.vr_size = max(args.vr_size // 2 * 2, 2)
    if stream_info(args.input)[0].get("color_transfer") in ("smpte2084", "arib-std-b67"):
        print("[!] HDR input: it is not tone mapped, so the colors will look washed out. "
              "Convert it to SDR first.", file=sys.stderr)
    total = min(n0, args.frames) if args.frames else n0

    out = args.output or args.input.with_name(
        f"{args.input.stem}_{args.format}.mp4")
    if out.resolve() == args.input.resolve():
        sys.exit("the output would overwrite the input: choose another -o")
    out.parent.mkdir(parents=True, exist_ok=True)

    max_disp_px = args.max_disp * w
    blur = args.disp_blur if args.disp_blur is not None else w * 0.006

    is_ovda = args.model.startswith("ovda")
    print(f"input     {w0}x{h0} @ {fps:.2f}fps, {n0} frames")
    print(f"process   {w}x{h}, model={args.model}, device={device}")
    if not is_ovda:
        print(f"weights   {DepthEstimator.resolve(args.model, args.model_path)}")
    print(f"stereo    disp_max={max_disp_px:.1f}px  conv={args.convergence}  "
          f"blur={blur:.1f}px  fill={args.fill}")
    print(f"output    {out}  [{args.format}]")

    if is_ovda:
        from ovda_depth import OVDADepthEstimator
        depth = OVDADepthEstimator(args.model, device, fp16=not args.fp32)
    else:
        depth = DepthEstimator(args.model, device, fp16=not args.fp32,
                               model_path=args.model_path)
    norm = DepthNormalizer(alpha=args.depth_ema)

    vr_maps = build_vr180_maps(w, h, args.vr_size, args.vr_fov) if args.format == "vr180" else None

    probe_frame = pack(np.zeros((h, w, 3), np.uint8),
                       np.zeros((h, w, 3), np.uint8), args.format, vr_maps)
    oh, ow = probe_frame.shape[:2]
    video_only = out.with_name(out.stem + ".video_only" + out.suffix)
    writer = open_writer(video_only, ow, oh, fps, args.crf, args.encoder)

    done = 0
    try:
        for i, bgr in enumerate(frame_reader(args.input, w0, h0, scale_w=args.width)):
            if args.frames and i >= args.frames:
                break
            if is_ovda:
                dn = norm(depth(bgr))
                left, right = make_stereo(bgr, dn, max_disp_px, args.convergence,
                                          blur, device, args.fill)
            else:
                dn_t = norm.call_tensor(depth.forward_tensor(bgr))
                left, right = make_stereo_from_tensor(
                    bgr, dn_t, max_disp_px, args.convergence, blur, device, args.fill)
            writer.stdin.write(pack(left, right, args.format, vr_maps).tobytes())
            done += 1
            if i % 10 == 0 or i + 1 == total:
                print(f"\r  frame {i+1}/{total}", end="", flush=True)
    except BrokenPipeError:
        pass  # the encoder died: its own message is already on screen, see below
    finally:
        print()
        try:
            writer.stdin.close()
        except BrokenPipeError:
            pass
        writer.wait()

    if writer.returncode:
        sys.exit(f"the video encoder failed after {done} frames "
                 "(try --encoder cpu if the message above is about NVENC)")
    if not done:
        video_only.unlink(missing_ok=True)
        sys.exit(f"no frames could be read from {args.input}")

    mux_audio(video_only, args.input, out, done / fps if args.frames else None)
    video_only.unlink()

    print(f"done -> {out}")
    if args.format == "vr180":
        print("for a viewer to recognize it as VR180, inject the metadata with")
        print("tools/spatial-media: the command is in docs/format-comparison.md")


if __name__ == "__main__":
    main()
