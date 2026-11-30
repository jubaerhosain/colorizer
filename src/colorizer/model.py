"""DDColor wrapper: predict Lab chroma (ab) for a frame, merge with full-res luminance."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .guided import guided_upsample_planes

_DDCOLOR_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "DDColor"

MODELS = {
    "large": "piddnad/ddcolor_modelscope",
    "tiny": "piddnad/ddcolor_paper_tiny",
    "artistic": "piddnad/ddcolor_artistic",
}


def _import_ddcolor():
    if not _DDCOLOR_ROOT.is_dir():
        raise RuntimeError(
            f"DDColor source not found at {_DDCOLOR_ROOT}. "
            "See README section 1 (git clone https://github.com/piddnad/DDColor third_party/DDColor)"
        )
    if str(_DDCOLOR_ROOT) not in sys.path:
        sys.path.insert(0, str(_DDCOLOR_ROOT))
    from ddcolor import DDColor  # noqa: PLC0415

    return DDColor


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(name: str = "large", device: torch.device | None = None, threads: int | None = None):
    """Load a DDColor model from Hugging Face (cached after first download)."""
    from huggingface_hub import PyTorchModelHubMixin  # noqa: PLC0415

    DDColor = _import_ddcolor()

    class DDColorHF(DDColor, PyTorchModelHubMixin):
        def __init__(self, config=None, **kwargs):
            if isinstance(config, dict):
                kwargs = {**config, **kwargs}
            super().__init__(**kwargs)

    device = device or pick_device()
    if device.type == "cpu":
        torch.set_num_threads(threads or os.cpu_count() or 4)
    repo = MODELS.get(name, name)
    model = DDColorHF.from_pretrained(repo).to(device).eval()
    return model


def bgr_to_l(frame_bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR -> float32 L channel (0..100), shape (H, W)."""
    img = frame_bgr.astype(np.float32) / 255.0
    return cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, 0]


class Colorizer:
    """Predict ab chroma at model resolution; compose final frames at full resolution."""

    def __init__(self, model, input_size: int = 512, device: torch.device | None = None,
                 half: bool = False):
        self.model = model
        self.input_size = int(input_size)
        self.device = device or next(model.parameters()).device
        # fp16 autocast only makes sense on CUDA
        self.half = bool(half) and self.device.type == "cuda"

    def _prep(self, frame_bgr: np.ndarray) -> np.ndarray:
        """uint8 BGR -> grayscale RGB float32 (3, S, S), as DDColor expects."""
        img = frame_bgr.astype(np.float32) / 255.0
        small = cv2.resize(img, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        l_small = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)[:, :, :1]
        gray_lab = np.concatenate([l_small, np.zeros_like(l_small), np.zeros_like(l_small)], axis=-1)
        return cv2.cvtColor(gray_lab, cv2.COLOR_LAB2RGB).transpose(2, 0, 1)

    @torch.inference_mode()
    def predict_ab_batch(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Return predicted ab for each frame as float32 arrays (S, S, 2)."""
        t = torch.from_numpy(np.stack([self._prep(f) for f in frames_bgr])).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            ab = self.model(t)
        ab = ab.float().cpu().numpy().transpose(0, 2, 3, 1)  # (B, S, S, 2)
        return [a.copy() for a in ab]

    def predict_ab(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self.predict_ab_batch([frame_bgr])[0]

    @staticmethod
    def compose(l_full: np.ndarray, ab_small: np.ndarray) -> np.ndarray:
        """Merge full-res L (H, W) with low-res ab -> uint8 BGR (H, W, 3)."""
        h, w = l_full.shape
        ab_t = torch.from_numpy(ab_small.transpose(2, 0, 1)).unsqueeze(0)
        ab_full = F.interpolate(ab_t, size=(h, w), mode="bilinear", align_corners=False)[0]
        ab_full = ab_full.numpy().transpose(1, 2, 0)
        lab = np.concatenate([l_full[:, :, None], ab_full], axis=-1).astype(np.float32)
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return np.clip(bgr * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---- YUV (native video) path -------------------------------------------------------------
# The source luma plane Y is passed through untouched; only chroma (U, V) is computed, at low
# resolution, from the model's ab prediction. Avoids every full-res color conversion.

# BT.709 limited range ("tv"), the usual HD video encoding.
_KR, _KB = 0.2126, 0.0722
_KG = 1.0 - _KR - _KB


def y_to_gray_small(y: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    """Limited-range luma plane (H, W) -> full-range grayscale uint8, resized to size
    (an int for a square, or (h, w))."""
    h, w = (size, size) if isinstance(size, int) else size
    small = cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.clip((small - 16.0) * (255.0 / 219.0) + 0.5, 0, 255).astype(np.uint8)


def gray_to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def chroma_uv(gray_small: np.ndarray, ab_small: np.ndarray,
              out_hw: tuple[int, int], warmth: float = 0.0,
              highlight_desat: float = 0.0, gray_full: np.ndarray | None = None,
              guide_radius: int = 0, guide_eps: float = 1e-2,
              saturation: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Colorize the small gray frame with ab, convert to BT.709 limited-range Cb/Cr and
    upsample to the 4:2:0 chroma plane size out_hw = (H/2, W/2).

    gray_full: full-range gray at out_hw (from the source luma). When given with guide_radius > 0,
    Cb/Cr are upsampled with a luma-guided filter so color follows the real edges; otherwise
    they are upsampled bilinearly.

    Highlight treatment (ramps in from Lab L=60 to L=90, so skin/walls are untouched):
    highlight_desat in [0, 1] removes that fraction of the predicted chroma, and warmth adds
    a cream tint (Lab b). DDColor is near-indifferent between cream and lavender for white
    fabric, so this keeps whites consistently warm-neutral. saturation scales all chroma."""
    g = gray_small.astype(np.float32) / 255.0
    l_small = cv2.cvtColor(cv2.merge([g, g, g]), cv2.COLOR_BGR2Lab)[:, :, :1]
    ab = ab_small.astype(np.float32) * saturation
    if highlight_desat or warmth:
        # 0 below L=60, ramping to 1 at L=90: only near-white areas are affected
        roll = np.clip((l_small - 60.0) / 30.0, 0.0, 1.0)
        if highlight_desat:
            ab *= 1.0 - highlight_desat * roll
        if warmth:
            ab[:, :, 1:] += warmth * roll
    lab = np.concatenate([l_small, ab], axis=-1)
    bgr = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)
    b, gch, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    yp = _KR * r + _KG * gch + _KB * b
    cb = (b - yp) * (224.0 / (2.0 * (1.0 - _KB))) + 128.0
    cr = (r - yp) * (224.0 / (2.0 * (1.0 - _KR))) + 128.0
    guided = gray_full is not None and guide_radius > 0
    guide_full = gray_full.astype(np.float32) / 255.0 if guided else None
    u, v = guided_upsample_planes(g, [cb, cr], guide_full, guide_radius if guided else 0,
                                  guide_eps, out_hw=out_hw)
    return (np.clip(u + 0.5, 0, 255).astype(np.uint8), np.clip(v + 0.5, 0, 255).astype(np.uint8))
