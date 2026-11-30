import numpy as np
import torch

from colorizer.ai_sharpen import AISharpener, SRVGGNetCompact


def _identity_model():
    """Zero the last conv: the network then outputs only its nearest-neighbour x4 upscale."""
    m = SRVGGNetCompact(num_feat=8, num_conv=2)
    with torch.no_grad():
        m.body[-1].weight.zero_()
        m.body[-1].bias.zero_()
    return m


def test_shape_and_limited_range_roundtrip():
    y = np.random.default_rng(0).integers(16, 236, (36, 64)).astype(np.uint8)
    flat = np.full((36, 64), 120, np.uint8)
    s = AISharpener(torch.device("cpu"), pre=0.5, model=_identity_model())
    out = s(y)
    assert out.shape == y.shape and out.dtype == np.uint8
    assert np.abs(s(flat).astype(int) - 120).max() <= 1          # limited range preserved


def test_pre_one_is_exact_identity_for_identity_model():
    y = np.random.default_rng(1).integers(16, 236, (20, 30)).astype(np.uint8)
    s = AISharpener(torch.device("cpu"), pre=1.0, model=_identity_model())
    assert np.abs(s(y).astype(int) - y.astype(int)).max() <= 1


def test_real_model_architecture_matches_released_layout():
    sd = SRVGGNetCompact().state_dict()
    assert sd["body.0.weight"].shape == (64, 3, 3, 3)
    assert sd["body.66.weight"].shape == (48, 64, 3, 3)   # 3 * 4 * 4 output channels
