import numpy as np
import pytest

from colorizer.temporal import ChromaSmoother, SceneCutDetector, flicker_score


def test_smoother_alpha_zero_is_passthrough():
    s = ChromaSmoother(0.0)
    a, b = np.ones((4, 4, 2), np.float32), np.full((4, 4, 2), 5, np.float32)
    s(a)
    np.testing.assert_allclose(s(b), b)


def test_smoother_ema_and_reset():
    s = ChromaSmoother(0.5)
    s(np.zeros((2, 2, 2), np.float32))
    np.testing.assert_allclose(s(np.full((2, 2, 2), 10, np.float32)), 5.0)
    s.reset()
    np.testing.assert_allclose(s(np.full((2, 2, 2), 10, np.float32)), 10.0)


def test_smoother_reduces_flicker():
    rng = np.random.default_rng(0)
    raw = [rng.normal(0, 10, (8, 8, 2)).astype(np.float32) for _ in range(50)]
    s = ChromaSmoother(0.7)
    smoothed = [s(x).copy() for x in raw]
    assert flicker_score(smoothed) < 0.5 * flicker_score(raw)


def test_smoother_rejects_bad_alpha():
    with pytest.raises(ValueError):
        ChromaSmoother(1.0)


def test_scene_cut_detector():
    d = SceneCutDetector(threshold=12.0)
    dark, bright = np.full((90, 160), 20, np.float32), np.full((90, 160), 80, np.float32)
    assert d(dark) is True           # first frame starts a scene
    assert d(dark + 1) is False      # small change
    assert d(bright) is True         # hard cut
    assert d(bright) is False


def test_flicker_score_skips_cuts():
    seq = [np.zeros((2, 2, 2)), np.full((2, 2, 2), 100.0), np.full((2, 2, 2), 100.0)]
    assert flicker_score(seq, cuts=[True, True, False]) == 0.0
