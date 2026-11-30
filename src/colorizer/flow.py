"""Motion-compensated temporal chroma smoothing.

Each frame, the previous *output* chroma is warped into the current frame along the optical flow
(OpenCV DIS, CPU) computed on the small gray frames the model sees. Where the flow is trustworthy
(forward-backward consistent, and the warped luma matches), the warped color dominates; where it is
not (occlusions, new objects, fast motion), the model's fresh prediction takes over. Tracked objects
therefore keep their hue instead of following the model's frame-to-frame color changes.
"""

from __future__ import annotations

import cv2
import numpy as np

_PRESETS = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
            "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
            "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}


class Motion:
    """Flow from the current frame back to the previous one, plus per-pixel confidence (0..1)."""

    def __init__(self, mx: np.ndarray, my: np.ndarray, conf: np.ndarray):
        self.mx, self.my, self.conf = mx, my, conf

    def warp(self, img: np.ndarray) -> np.ndarray:
        """Sample an image of the previous frame at the current frame's positions."""
        return cv2.remap(img, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class FlowWarper:
    """Optical flow between consecutive gray frames + a per-pixel confidence of the warp."""

    def __init__(self, preset: str = "fast", fb_tol: float = 1.0, photo_tol: float = 12.0):
        self.dis = cv2.DISOpticalFlow_create(_PRESETS[preset])
        self.fb_tol = fb_tol          # forward-backward mismatch (px) at which confidence ~ 0.37
        self.photo_tol = photo_tol    # warped-luma error (0..255) at which confidence ~ 0.37
        self._grid: np.ndarray | None = None

    def __call__(self, prev_gray: np.ndarray, gray: np.ndarray) -> Motion:
        back = self.dis.calc(gray, prev_gray, None)   # current -> previous
        fwd = self.dis.calc(prev_gray, gray, None)    # previous -> current
        h, w = gray.shape
        if self._grid is None or self._grid.shape[:2] != (h, w):
            xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid = np.dstack([xs, ys])
        m = self._grid + back
        mot = Motion(np.ascontiguousarray(m[:, :, 0]), np.ascontiguousarray(m[:, :, 1]), None)
        fb = back + mot.warp(fwd)                               # ~0 where consistent
        fb_err = np.sum(fb * fb, axis=-1) / (self.fb_tol ** 2)
        photo = (gray.astype(np.float32) - mot.warp(prev_gray).astype(np.float32)) / self.photo_tol
        conf = np.exp(-fb_err - photo * photo)
        conf[(mot.mx < 0) | (mot.mx > w - 1) | (mot.my < 0) | (mot.my > h - 1)] = 0.0
        mot.conf = cv2.GaussianBlur(conf, (0, 0), 1.5)  # soften speckle so masks don't sparkle
        return mot


class MotionTracker:
    """Feed gray frames in order; returns the Motion from the previous frame (None after a cut)."""

    def __init__(self, preset: str = "fast"):
        self.warper = FlowWarper(preset)
        self._prev: np.ndarray | None = None

    def __call__(self, gray: np.ndarray, cut: bool) -> Motion | None:
        prev, self._prev = self._prev, gray
        if prev is None or cut or prev.shape != gray.shape:
            return None
        return self.warper(prev, gray)


class FlowSmoother:
    """out_t = w·warp(out_{t-1}) + (1-w)·ab_t with w = alpha·confidence.
    Pass motion=None to start fresh (first frame, scene cut)."""

    def __init__(self, alpha: float = 0.9):
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        self.alpha = alpha
        self._out: np.ndarray | None = None

    def __call__(self, ab: np.ndarray, motion: Motion | None) -> np.ndarray:
        ab = ab.astype(np.float32)
        if motion is None or self._out is None or self.alpha == 0.0 or self._out.shape != ab.shape:
            out = ab.copy()
        else:
            w = (self.alpha * motion.conf)[:, :, None]
            out = w * motion.warp(self._out) + (1.0 - w) * ab
        self._out = out
        return out


class MotionFlicker:
    """Flicker metric that follows motion: mean |ab_t - warp(ab_{t-1})| over confidently tracked
    pixels, for several ab sequences at once (e.g. raw model output and final output).
    Sampled on a coarse grid (every `step` pixels) to stay cheap."""

    def __init__(self, n: int = 2, step: int = 4):
        self.step = step
        self._prev: list[np.ndarray] | None = None
        self.sums = [0.0] * n
        self.count = 0

    def update(self, motion: Motion | None, abs_: list[np.ndarray]) -> None:
        if motion is not None and self._prev is not None:
            k = self.step
            conf = motion.conf[::k, ::k]
            denom = float(conf.sum()) + 1e-6
            sub = Motion(motion.mx[::k, ::k].copy(), motion.my[::k, ::k].copy(), conf)
            for i, (a, p) in enumerate(zip(abs_, self._prev)):
                diff = np.abs(a[::k, ::k] - sub.warp(p)).mean(axis=-1)
                self.sums[i] += float((diff * conf).sum()) / denom
            self.count += 1
        self._prev = [a.astype(np.float32, copy=False) for a in abs_]

    def scores(self) -> list[float]:
        return [s / max(self.count, 1) for s in self.sums]
