import numpy as np
import pytest

from colorizer.pipeline import keyframe_schedule


def _items(n, cuts=()):
    # frame value encodes its index so the fake model can return it as "ab"
    return [(np.full((2, 2, 3), i, np.uint8), np.zeros((2, 2), np.float32), i in cuts or i == 0)
            for i in range(n)]


class FakeModel:
    def __init__(self):
        self.calls = []

    def __call__(self, frames):
        self.calls.append(len(frames))
        return [np.full((1, 1, 2), float(f[0, 0, 0]), np.float32) for f in frames]


@pytest.mark.parametrize("batch", [1, 2, 5])
def test_stride1_predicts_every_frame(batch):
    m = FakeModel()
    out = list(keyframe_schedule(_items(7), m, stride=1, batch=batch))
    assert [float(it.ab[0, 0, 0]) for it in out] == list(range(7))
    assert sum(m.calls) == 7 and max(m.calls) <= batch


@pytest.mark.parametrize("batch", [1, 3])
def test_stride_interpolates_linearly(batch):
    m = FakeModel()
    out = list(keyframe_schedule(_items(7), m, stride=3, batch=batch))
    assert [it.key for it in out] == [True, False, False, True, False, False, True]
    # ab = frame index because keys are 0,3,6 and interpolation is linear
    np.testing.assert_allclose([it.ab[0, 0, 0] for it in out], range(7))
    assert sum(m.calls) == 3


def test_trailing_frames_hold_last_key():
    out = list(keyframe_schedule(_items(5), FakeModel(), stride=3, batch=2))
    assert [float(it.ab[0, 0, 0]) for it in out] == [0, 1, 2, 3, 3]


def test_scene_cut_forces_key_and_blocks_interpolation():
    out = list(keyframe_schedule(_items(8, cuts={2}), FakeModel(), stride=4, batch=1))
    assert [it.key for it in out] == [True, False, True, False, False, False, True, False]
    # frame 1 holds frame 0's color (no blending across the cut at 2)
    assert [float(it.ab[0, 0, 0]) for it in out] == [0, 0, 2, 3, 4, 5, 6, 6]


def test_order_and_count_preserved_with_big_batch():
    out = list(keyframe_schedule(_items(50, cuts={10, 11, 30}), FakeModel(), stride=4, batch=4))
    assert len(out) == 50
    assert [int(it.model_input[0, 0, 0]) for it in out] == list(range(50))
    assert all(it.ab is not None for it in out)
