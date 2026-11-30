import cv2
import numpy as np
import pytest

from colorizer.flow import FlowSmoother, MotionFlicker, MotionTracker


def _textured(h=96, w=96, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (h // 4, w // 4)).astype(np.uint8)
    return cv2.GaussianBlur(cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 1.0)


def _shift(img, dx):
    return np.roll(img, dx, axis=1)


def test_tracked_color_follows_motion_and_ignores_model_flip():
    """A colored patch moves right 2 px/frame; the model flips its hue every frame.
    The smoother should keep the first hue on the patch (tracked) instead of flipping."""
    base = _textured()
    patch = np.zeros((96, 96), bool)
    patch[30:60, 20:50] = True
    s, tr = FlowSmoother(alpha=0.9), MotionTracker()
    out = None
    for t in range(8):
        gray = _shift(base, 2 * t)
        m = _shift(patch, 2 * t)
        ab = np.zeros((96, 96, 2), np.float32)
        ab[m, 0] = 40.0 if t % 2 == 0 else -40.0   # model's hue flips each frame
        out = s(ab, tr(gray, t == 0))
    inner = _shift(patch, 14)
    inner[:, :] &= np.roll(inner, 6, axis=1) & np.roll(inner, -6, axis=1)  # stay off the borders
    # plain per-frame output would be -40 at t=7; tracked output stays strongly positive
    assert out[inner, 0].mean() > 10


def test_cut_and_zero_alpha_pass_through():
    g = _textured()
    ab = np.full((96, 96, 2), 7.0, np.float32)
    tr = MotionTracker()
    s = FlowSmoother(alpha=0.0)
    s(np.zeros_like(ab), tr(g, True))
    assert np.allclose(s(ab, tr(g, False)), 7.0)
    s2 = FlowSmoother(alpha=0.9)
    s2(np.zeros_like(ab), tr(g, False))
    assert tr(g, True) is None                      # scene cut -> no motion
    assert np.allclose(s2(ab, None), 7.0)
    with pytest.raises(ValueError):
        FlowSmoother(1.0)


def test_static_scene_converges_toward_model():
    g = _textured()
    s, tr = FlowSmoother(alpha=0.5), MotionTracker()
    s(np.zeros((96, 96, 2), np.float32), tr(g, True))
    for _ in range(20):
        out = s(np.full((96, 96, 2), 10.0, np.float32), tr(g, False))
    assert np.allclose(out, 10.0, atol=0.5)


def test_motion_flicker_scores_steady_lower_than_flipping():
    base = _textured()
    mf, tr = MotionFlicker(2), MotionTracker()
    for t in range(6):
        gray = _shift(base, 2 * t)
        steady = np.full((96, 96, 2), 5.0, np.float32)
        flip = np.full((96, 96, 2), 5.0 if t % 2 else -5.0, np.float32)
        mf.update(tr(gray, t == 0), [steady, flip])
    s_steady, s_flip = mf.scores()
    assert s_steady < 0.1 and s_flip > 5
