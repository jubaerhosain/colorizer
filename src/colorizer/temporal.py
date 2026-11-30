"""Temporal chroma smoothing to suppress per-frame color flicker, with scene-cut resets."""

from __future__ import annotations

import cv2
import numpy as np


class SceneCutDetector:
    """Flags a cut when mean |ΔL| between consecutive downscaled frames exceeds a threshold (L in 0..100)."""

    def __init__(self, threshold: float = 12.0, size: int = 64):
        self.threshold = threshold
        self.size = size
        self._prev: np.ndarray | None = None
        self.last_score = 0.0

    def __call__(self, l_full: np.ndarray) -> bool:
        small = cv2.resize(l_full, (self.size, self.size), interpolation=cv2.INTER_AREA)
        prev, self._prev = self._prev, small
        if prev is None:
            self.last_score = 0.0
            return True
        self.last_score = float(np.mean(np.abs(small - prev)))
        return self.last_score > self.threshold


class ChromaSmoother:
    """Exponential moving average over ab: out_t = alpha*out_{t-1} + (1-alpha)*ab_t.

    alpha=0 disables smoothing. reset() starts fresh (used on scene cuts).
    """

    def __init__(self, alpha: float = 0.6):
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        self.alpha = alpha
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def __call__(self, ab: np.ndarray) -> np.ndarray:
        if self._state is None or self.alpha == 0.0 or self._state.shape != ab.shape:
            self._state = ab.astype(np.float32, copy=True)
        else:
            self._state = self.alpha * self._state + (1.0 - self.alpha) * ab
        return self._state


def flicker_score(ab_seq: list[np.ndarray], cuts: list[bool] | None = None) -> float:
    """Mean absolute frame-to-frame change of ab, skipping transitions into a cut. Lower = steadier."""
    diffs = []
    for i in range(1, len(ab_seq)):
        if cuts and cuts[i]:
            continue
        diffs.append(float(np.mean(np.abs(ab_seq[i] - ab_seq[i - 1]))))
    return float(np.mean(diffs)) if diffs else 0.0
