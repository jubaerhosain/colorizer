"""Luma-guided chroma upsampling (fast guided filter, He & Sun 2015).

The model predicts ab on a small grid. Upsampling it bilinearly makes color bleed across edges.
Instead, fit a local linear model ab ≈ A·L + B on the small grid (L = the gray frame the model saw),
upsample the smooth coefficients A, B and apply them to the full-resolution luma, so color edges
snap to luma edges.
"""

from __future__ import annotations

import cv2
import numpy as np


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_upsample_planes(guide_small: np.ndarray, planes: list[np.ndarray],
                           guide_full: np.ndarray | None, radius: int = 4,
                           eps: float = 1e-2,
                           out_hw: tuple[int, int] | None = None) -> list[np.ndarray]:
    """guide_small (h, w) and guide_full (H, W): float32 luma in 0..1. planes: 2-D (h, w) arrays
    to upsample. Returns a list of float32 (H, W) planes.

    radius is in small-grid pixels; eps (in units of luma variance) controls edge sensitivity:
    larger = smoother, less film grain leaking into the color. radius <= 0 or guide_full None ->
    plain bilinear to out_hw (which defaults to guide_full's shape).
    Works on contiguous 2-D planes with OpenCV calls (much faster than numpy on (h, w, C))."""
    if out_hw is None:
        if guide_full is None:
            raise ValueError("need guide_full or out_hw")
        out_hw = guide_full.shape[:2]
    H, W = out_hw
    planes = [np.ascontiguousarray(p, dtype=np.float32) for p in planes]
    if radius <= 0 or guide_full is None:
        return [cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR) for p in planes]
    I = np.ascontiguousarray(guide_small, dtype=np.float32)
    G = np.ascontiguousarray(guide_full, dtype=np.float32)
    mean_I = _box(I, radius)
    var_I = _box(I * I, radius) - mean_I * mean_I
    out = []
    for p in planes:
        mean_p = _box(p, radius)
        a = (_box(I * p, radius) - mean_I * mean_p) / (var_I + eps)
        b = mean_p - a * mean_I
        a_up = cv2.resize(_box(a, radius), (W, H), interpolation=cv2.INTER_LINEAR)
        b_up = cv2.resize(_box(b, radius), (W, H), interpolation=cv2.INTER_LINEAR)
        out.append(cv2.add(cv2.multiply(a_up, G), b_up))
    return out


def guided_upsample(guide_small: np.ndarray, src_small: np.ndarray, guide_full: np.ndarray,
                    radius: int = 4, eps: float = 1e-2) -> np.ndarray:
    """(h, w, C) version of guided_upsample_planes. Returns (H, W, C) float32."""
    src = src_small.reshape(*guide_small.shape, -1)
    return np.dstack(guided_upsample_planes(guide_small, [src[:, :, c] for c in range(src.shape[-1])],
                                            guide_full, radius, eps))
