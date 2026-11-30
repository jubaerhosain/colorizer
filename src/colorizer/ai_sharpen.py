"""AI luma restoration for `--restore ai`: Real-ESRGAN realesr-general-x4v3 (SRVGGNetCompact, BSD-3).

Each frame's luma is downscaled by `pre` (soft old film holds its real detail in fewer pixels),
upscaled x4 by the model, which also removes grain and compression artifacts, then resized back to
the frame size. `denoise` (0..1) blends the general model with its weak-denoise variant, as in
Real-ESRGAN's own inference script: higher = cleaner but flatter ("painted") texture.

Per-frame models make grain shimmer slightly between frames; the CLI pairs this with a light temporal
denoise at encode time (POST_FILTERS). Slow: ~5 frames/s at 1080p on a 4 GB laptop GPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
WEIGHTS = ("realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth")
CACHE_DIR = Path.home() / ".cache" / "colorizer"
POST_FILTERS = ["hqdn3d=0:0:3:0"]  # luma temporal only: calms per-frame grain shimmer


class SRVGGNetCompact(nn.Module):
    """Real-ESRGAN's compact SR network (num_feat=64, num_conv=32, PReLU), x4."""

    def __init__(self, num_feat: int = 64, num_conv: int = 32, upscale: int = 4):
        super().__init__()
        self.upscale = upscale
        body: list[nn.Module] = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def _weights_path(name: str) -> Path:
    path = CACHE_DIR / name
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(_URL + name, str(path))
    return path


def load_model(denoise: float = 0.5) -> SRVGGNetCompact:
    """Download (once, ~5 MB each) and blend the two Real-ESRGAN weight sets."""
    sds = []
    for name in WEIGHTS:
        sd = torch.load(_weights_path(name), map_location="cpu", weights_only=True)
        sds.append(sd.get("params", sd))
    general, wdn = sds
    model = SRVGGNetCompact()
    model.load_state_dict({k: denoise * general[k] + (1.0 - denoise) * wdn[k] for k in general})
    return model.eval()


class AISharpener:
    """Callable: limited-range luma plane (H, W) uint8 -> restored luma plane, same shape."""

    def __init__(self, device: torch.device, denoise: float = 0.5, pre: float = 0.5,
                 model: nn.Module | None = None):
        self.device = device
        self.half = device.type == "cuda"
        self.pre = pre
        model = model if model is not None else load_model(denoise)
        self.model = model.to(device).half() if self.half else model.to(device).float()

    @torch.inference_mode()
    def __call__(self, y: np.ndarray) -> np.ndarray:
        h, w = y.shape
        t = torch.from_numpy(np.ascontiguousarray(y)).to(self.device)
        t = t.half() if self.half else t.float()
        g = ((t - 16.0) / 219.0).clamp(0, 1)[None, None]          # limited -> full range 0..1
        if self.pre != 1.0:
            ph, pw = max(2, round(h * self.pre)), max(2, round(w * self.pre))
            g = F.interpolate(g, size=(ph, pw), mode="area")
        out = self.model(g.expand(1, 3, -1, -1).contiguous()).float().clamp(0, 1).mean(1, keepdim=True)
        out = F.interpolate(out, size=(h, w), mode="area")[0, 0]
        return (out * 219.0 + 16.5).clamp(0, 255).byte().cpu().numpy()   # back to limited range
