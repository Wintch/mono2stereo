"""
Wrapper de oVDA (Online Video Depth Anything) con la misma interfaz que
DepthEstimator en stereo3d.py: __call__(bgr) -> np.ndarray float32 HxW de
profundidad inversa (mayor = mas cerca). A diferencia de DepthEstimator, mantiene
un cache temporal entre llamadas -- hay que invocarlo en orden estricto de frames,
un solo video a la vez.

Requiere el codigo de oVDA en tools/ovda_test/ (src/, configs/, checkpoints/).
Licencia mixta: la parte de Video Depth Anything es Apache 2.0, el resto es
NC-SA-UHDV1.0 (no comercial) -- ver tools/ovda_test/LICENSE.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

_OVDA_DIR = Path(__file__).parent / "tools" / "ovda_test"
if str(_OVDA_DIR) not in sys.path:
    sys.path.insert(0, str(_OVDA_DIR))

from src.models.video_depth import onlineVideoDepthAnything  # noqa: E402
from src.models.utils.preprocessing import VideoPreprocessor  # noqa: E402


class OVDADepthEstimator:
    CONFIGS = {
        "ovda-c16": "oVDA_c16.yaml",
        "ovda-c8": "oVDA_c8.yaml",
    }

    def __init__(self, variant="ovda-c16", device="cuda", fp16=True, input_size=1080):
        cfg_path = _OVDA_DIR / "configs" / self.CONFIGS[variant]
        with open(cfg_path) as f:
            config = yaml.safe_load(f)
        self.model = onlineVideoDepthAnything(**config["net"])
        ckpt = torch.load(_OVDA_DIR / "checkpoints" / Path(config["pretrained_path"]).name,
                          map_location="cpu")
        self.model.load_state_dict(ckpt)
        self.model.eval()
        self.model.to(device)
        self.fp32 = not fp16
        if fp16:
            self.model.half()

        self.device = device
        self.input_size = input_size
        self.pre = VideoPreprocessor(input_size=input_size, device="cpu",
                                     ensure_multiple_of=14, keep_aspect_ratio=True,
                                     resize_method="lower_bound")

        self.cache_size = self.model.cache_size
        self.input_cache = None
        self.mask_indices = None
        self.input_position = None
        self.cache_pos = 0
        self.orig_hw = None

    @torch.no_grad()
    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.orig_hw is None:
            self.orig_hw = bgr.shape[:2]

        proc = self.pre.preprocess(np.expand_dims(rgb, 0)).to(self.device)
        proc = proc.half() if not self.fp32 else proc

        if self.input_cache is None:
            _, _, _, h, w = proc.shape
            self.input_cache = self.model.setup_cache(h, w, self.device)
            if not self.fp32:
                for key in self.input_cache:
                    self.input_cache[key] = self.input_cache[key].half()
            self.mask_indices = torch.tensor(list(range(1, self.cache_size)), device=self.device)
            self.input_position = torch.tensor([0, 1], device=self.device)

        depth_pred, output_cache = self.model.forward(
            proc, self.input_cache, self.mask_indices, self.input_position)
        depth_pred = depth_pred.squeeze(1).unflatten(0, (1, 1))
        depth = depth_pred.squeeze().float().cpu().numpy()

        # actualizacion de cache, identica a lazy_forward en video_depth.py
        cache_size = self.cache_pos
        if cache_size == self.cache_size - 1:
            for key in self.input_cache:
                self.input_cache[key] = torch.cat(
                    [self.input_cache[key][:, :, :, 1:cache_size, :], output_cache[key],
                     torch.zeros_like(output_cache[key])], dim=3)
        else:
            for key in self.input_cache:
                self.input_cache[key][:, :, :, cache_size, :] = output_cache[key][:, :, :, 0, :]

        self.cache_pos = min(cache_size + 1, self.cache_size - 1)
        remaining = list(range(self.cache_pos, self.cache_size))
        padding = [self.cache_size - 1] * (self.cache_pos - 1)
        self.mask_indices = torch.tensor(remaining + padding, device=self.device)
        self.input_position = torch.tensor([self.cache_pos, self.cache_pos], device=self.device)

        h0, w0 = self.orig_hw
        depth_full = cv2.resize(depth, (w0, h0), interpolation=cv2.INTER_CUBIC)
        return depth_full.astype(np.float32)
