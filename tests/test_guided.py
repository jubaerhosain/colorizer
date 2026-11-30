import cv2
import numpy as np

from colorizer.guided import guided_upsample


def _edge(h, w, at):
    g = np.zeros((h, w), np.float32)
    g[:, at:] = 1.0
    return g


def test_radius_zero_is_bilinear_shape():
    out = guided_upsample(np.zeros((8, 8), np.float32), np.ones((8, 8, 2), np.float32),
                          np.zeros((32, 40), np.float32), radius=0)
    assert out.shape == (32, 40, 2) and np.allclose(out, 1.0)


def test_color_snaps_to_full_res_luma_edge():
    # small grid: luma edge at x=8 of 16, color red on the bright side but blurry (model-like)
    small_g = _edge(16, 16, 8)
    a = cv2.blur(_edge(16, 16, 8) * 40.0, (5, 1))   # color step, blurred horizontally
    ab = np.dstack([a, np.zeros_like(a)]).astype(np.float32)
    full_g = _edge(64, 64, 32)
    guided = guided_upsample(small_g, ab, full_g, radius=2, eps=1e-3)[:, :, 0]
    bilin = guided_upsample(small_g, ab, full_g, radius=0)[:, :, 0]
    # just left of the edge: guided keeps it near neutral; bilinear bleeds red into it
    assert guided[32, 28:31].mean() < bilin[32, 28:31].mean() - 5
    # just right of the edge: guided is redder (sharper transition)
    assert guided[32, 32:35].mean() > bilin[32, 32:35].mean() + 5


def test_flat_luma_gives_smoothed_color():
    g = np.full((16, 16), 0.5, np.float32)
    ab = np.full((16, 16, 2), 10.0, np.float32)
    out = guided_upsample(g, ab, np.full((48, 48), 0.5, np.float32), radius=3)
    assert np.allclose(out, 10.0, atol=1e-3)
