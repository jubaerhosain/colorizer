import pytest

from colorizer.restore import restore_filters


def test_off_is_empty():
    assert restore_filters("off") == []


def test_light_sharpens_luma_only():
    assert restore_filters("light") == ["cas=strength=0.4:planes=1"]


def test_film_denoises_before_sharpening_and_deflicker_first():
    f = restore_filters("film", deflicker=True)
    assert f[0].startswith("deflicker") and f[1].startswith("hqdn3d") and f[2].startswith("cas")


def test_sharpen_override():
    assert restore_filters("film", sharpen=0) == ["hqdn3d=2:0:4:0"]
    assert restore_filters("light", sharpen=0.25) == ["cas=strength=0.25:planes=1"]
    assert restore_filters("off", sharpen=0.3) == ["cas=strength=0.3:planes=1"]
    assert restore_filters("off", deflicker=True) == ["deflicker=size=5:mode=pm"]


def test_ai_preset_has_no_ffmpeg_sharpen_unless_asked():
    assert restore_filters("ai") == []
    assert restore_filters("ai", deflicker=True) == ["deflicker=size=5:mode=pm"]
    assert restore_filters("ai", sharpen=0.2) == ["cas=strength=0.2:planes=1"]


def test_unknown_preset():
    with pytest.raises(ValueError):
        restore_filters("max")
