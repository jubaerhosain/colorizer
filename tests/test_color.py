import numpy as np

from colorizer.model import chroma_uv, y_to_gray_small


def test_y_to_gray_maps_limited_to_full_range():
    y = np.array([[16, 235], [126, 126]], np.uint8)
    g = y_to_gray_small(np.repeat(np.repeat(y, 8, 0), 8, 1), 2)
    assert g[0, 0] == 0 and g[0, 1] == 255 and abs(int(g[1, 0]) - 128) <= 1


def test_zero_ab_gives_neutral_chroma():
    gray = np.full((32, 32), 140, np.uint8)
    u, v = chroma_uv(gray, np.zeros((32, 32, 2), np.float32), (20, 30))
    assert u.shape == v.shape == (20, 30)
    assert np.all(np.abs(u.astype(int) - 128) <= 1) and np.all(np.abs(v.astype(int) - 128) <= 1)


def test_warm_ab_raises_v_and_blue_ab_raises_u():
    gray = np.full((16, 16), 128, np.uint8)
    warm = np.dstack([np.full((16, 16), 30.0), np.full((16, 16), 30.0)]).astype(np.float32)  # +a +b: orange/red
    u, v = chroma_uv(gray, warm, (8, 8))
    assert v.mean() > 140 and u.mean() < 128
    blue = np.dstack([np.zeros((16, 16)), np.full((16, 16), -40.0)]).astype(np.float32)      # -b: blue
    u, v = chroma_uv(gray, blue, (8, 8))
    assert u.mean() > 140


def test_warmth_shifts_highlights_toward_yellow():
    gray = np.full((16, 16), 245, np.uint8)
    zero = np.zeros((16, 16, 2), np.float32)
    u0, v0 = chroma_uv(gray, zero, (8, 8))
    u, v = chroma_uv(gray, zero, (8, 8), warmth=6.0)
    assert u.mean() < u0.mean() - 2      # yellow = less blue
    assert abs(float(v.mean()) - float(v0.mean())) <= 4  # Lab yellow carries a little red


def test_highlight_treatment_leaves_midtones_alone():
    gray = np.full((16, 16), 100, np.uint8)          # L ~ 42: below the highlight ramp
    ab = np.dstack([np.full((16, 16), 20.0), np.full((16, 16), -20.0)]).astype(np.float32)
    plain = chroma_uv(gray, ab, (8, 8))
    treated = chroma_uv(gray, ab, (8, 8), warmth=8.0, highlight_desat=0.6)
    assert all(np.array_equal(a, b) for a, b in zip(plain, treated))


def test_highlight_desat_neutralizes_tinted_whites():
    gray = np.full((16, 16), 250, np.uint8)
    lavender = np.dstack([np.full((16, 16), 8.0), np.full((16, 16), -10.0)]).astype(np.float32)
    u0, v0 = chroma_uv(gray, lavender, (8, 8))
    u1, v1 = chroma_uv(gray, lavender, (8, 8), highlight_desat=0.8)
    assert abs(u1.mean() - 128) < abs(u0.mean() - 128) and abs(v1.mean() - 128) < abs(v0.mean() - 128)
