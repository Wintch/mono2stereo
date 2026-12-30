#!/usr/bin/env python3
"""
Checks the video input and output of stereo3d.py with small generated clips.
No depth model, no GPU and no network needed; takes a few seconds.

    .venv/bin/python -m unittest discover -s tests -v
"""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stereo3d as S


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)


def streams(path):
    return subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
         str(path)], capture_output=True, text=True, check=True).stdout.split()


class VideoIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = d = Path(cls.tmp.name)
        # top half red, bottom half blue: shows a wrong orientation at once
        ffmpeg("-f", "lavfi", "-i", "color=red:s=320x90:r=10:d=1", "-f", "lavfi",
               "-i", "color=blue:s=320x90:r=10:d=1", "-f", "lavfi", "-i", "sine=440:d=1",
               "-filter_complex", "[0][1]vstack", "-pix_fmt", "yuv420p", "-c:v", "libx264",
               "-c:a", "aac", d / "plain.mp4")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=322x182:r=10:d=1", "-vf",
               "format=yuv444p,crop=321:181", "-c:v", "ffv1", d / "odd.mkv")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def frames(self, name, width=None):
        w, h, _fps, _n = S.probe(self.d / name)
        return list(S.frame_reader(self.d / name, w, h, scale_w=width))

    def test_plain(self):
        fr = self.frames("plain.mp4")
        self.assertEqual((len(fr), fr[0].shape), (10, (180, 320, 3)))

    def test_rotated_video_is_read_upright(self):
        try:
            ffmpeg("-display_rotation", "90", "-i", self.d / "plain.mp4", "-c", "copy",
                   self.d / "rotated.mp4")
        except subprocess.CalledProcessError:
            self.skipTest("making the clip needs ffmpeg 6.0 or newer")
        self.assertEqual(S.probe(self.d / "rotated.mp4")[:2], (180, 320))
        frame = self.frames("rotated.mp4")[0]
        self.assertEqual(frame.shape, (320, 180, 3))
        # each half of the picture is one flat color; a wrong size mixes them
        for side in (frame[:, 10:80], frame[:, 100:170]):
            self.assertLess(int(np.ptp(side.reshape(-1, 3), axis=0).max()), 12)

    def test_odd_sizes_become_even(self):
        self.assertEqual(self.frames("odd.mkv")[0].shape, (180, 320, 3))
        self.assertEqual(S.output_size(720, 1280, 480), (480, 852))
        self.assertEqual(S.output_size(1920, 1080, 853), (852, 480))
        self.assertEqual(S.output_size(1920, 1080), (1920, 1080))

    def test_scaled_frames_match_the_announced_size(self):
        w, h, _fps, _n = S.probe(self.d / "plain.mp4")
        for width in (100, 131, 200, 317):
            ow, oh = S.output_size(w, h, width)
            fr = self.frames("plain.mp4", width)
            self.assertEqual((len(fr), fr[0].shape), (10, (oh, ow, 3)))

    def test_truncated_input_is_reported(self):
        ffmpeg("-i", self.d / "plain.mp4", "-c", "copy", "-f", "mpegts", self.d / "whole.ts")
        data = bytearray((self.d / "whole.ts").read_bytes())
        data[len(data) // 3:len(data) // 2] = bytes(len(data) // 2 - len(data) // 3)
        (self.d / "damaged.ts").write_bytes(data)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.frames("damaged.ts")
        self.assertIn("errors while decoding", err.getvalue())

    def test_encoder_falls_back_to_the_cpu(self):
        with mock.patch.object(S, "nvenc_works", return_value=False):
            self.assertIn("libx264", S.encoder_args(3840, 18))
            self.assertIn("libx265", S.encoder_args(7680, 18))
        with mock.patch.object(S, "nvenc_works", return_value=True):
            self.assertIn("h264_nvenc", S.encoder_args(3840, 18))
            self.assertIn("libx264", S.encoder_args(3840, 18, "cpu"))

    def test_the_measured_stream_is_the_decoded_one(self):
        ffmpeg("-f", "lavfi", "-i", "color=red:s=320x180:r=10:d=1", "-f", "lavfi", "-i",
               "color=blue:s=640x360:r=10:d=1", "-map", "0", "-map", "1", "-c:v", "ffv1",
               "-disposition:v:0", "0", "-disposition:v:1", "default", self.d / "two.mkv")
        fr = self.frames("two.mkv")
        self.assertEqual((len(fr), fr[0].shape), (10, (180, 320, 3)))

    def test_non_square_pixels(self):
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=720x576:r=10:d=1", "-vf", "setsar=64/45",
               "-c:v", "ffv1", self.d / "dvd.mkv")
        self.assertEqual(S.probe(self.d / "dvd.mkv")[:2], (1024, 576))
        self.assertEqual(self.frames("dvd.mkv")[0].shape, (576, 1024, 3))

    def test_colors_survive(self):
        green = np.zeros((720, 1280, 3), np.uint8)
        green[:] = (40, 200, 60)
        wr = S.open_writer(self.d / "green.mp4", 1280, 720, 10, 12, "cpu")
        for _ in range(3):
            wr.stdin.write(green.tobytes())
        wr.stdin.close()
        self.assertEqual(wr.wait(), 0)
        self.assertEqual(S.stream_info(self.d / "green.mp4")[0].get("color_space"), "bt709")
        ffmpeg("-i", self.d / "green.mp4", "-c", "copy", "-bsf:v",
               "h264_metadata=matrix_coefficients=2", self.d / "untagged.mp4")
        for name in ("green.mp4", "untagged.mp4"):
            diff = np.abs(self.frames(name)[0].astype(int) - green)
            self.assertLess(diff.max(), 6, name)

    def test_partial_conversion_into_a_new_folder(self):
        class FlatDepth:
            resolve = staticmethod(lambda *a: "test")

            def __init__(self, *a, **k):
                pass

            def forward_tensor(self, bgr):
                h, w = bgr.shape[:2]
                return S.torch.linspace(0, 1, w).repeat(h, 1)

        out = self.d / "new" / "folder" / "out.mp4"
        argv = ["stereo3d.py", str(self.d / "plain.mp4"), "--cpu", "--encoder", "cpu",
                "--frames", "4", "--format", "vr180", "--vr-size", "101", "-o", str(out)]
        with mock.patch.object(S, "DepthEstimator", FlatDepth), \
                mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            S.main()
        self.assertEqual(S.probe(out)[:2], (200, 100))
        self.assertLess(float(S.stream_info(out)[1]["duration"]), 0.6)  # the source lasts 1 s
        self.assertEqual([p.name for p in out.parent.iterdir()], ["out.mp4"])

    def test_write_and_attach_audio(self):
        for audio in ("aac", "pcm_u8"):  # the second one does not fit in an MP4 as it is
            src = self.d / f"{audio}.mkv"
            ffmpeg("-i", self.d / "plain.mp4", "-c:v", "copy", "-c:a", audio, src)
            video, out = self.d / "video.mp4", self.d / f"{audio}.mp4"
            wr = S.open_writer(video, 320, 180, 10, 30, "cpu")
            for f in self.frames("plain.mp4"):
                wr.stdin.write(f.tobytes())
            wr.stdin.close()
            self.assertEqual(wr.wait(), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                S.mux_audio(video, src, out)
            self.assertEqual(streams(out), ["h264", "aac"])


if __name__ == "__main__":
    unittest.main()
