"""Optional luma restoration before colorizing: ffmpeg filters run inside the decode process.

The colorizer keeps the source luma, so output sharpness == input sharpness. Old film is often soft
and grainy; these presets clean the luma up. Order matters: deflicker -> denoise -> sharpen
(sharpening first would sharpen the grain too). Chroma is left untouched (it is replaced anyway).
"""

from __future__ import annotations

PRESETS = ("off", "light", "film", "ai")
DEFAULT_SHARPEN = 0.4
_DENOISE = "hqdn3d=2:0:4:0"           # gentle: luma spatial 2, luma temporal 4, chroma 0
_DEFLICKER = "deflicker=size=5:mode=pm"


def restore_filters(preset: str = "off", sharpen: float | None = None,
                    deflicker: bool = False) -> list[str]:
    """ffmpeg -vf filters for a preset (run while decoding). sharpen overrides the cas strength
    (0 = no sharpening). "ai" does its denoise/sharpen in Python (ai_sharpen.py), so its ffmpeg
    part is only deflicker, plus cas if sharpen is given explicitly."""
    if preset not in PRESETS:
        raise ValueError(f"unknown restore preset {preset!r}; choose from {PRESETS}")
    filters = [_DEFLICKER] if deflicker else []
    if preset == "film":
        filters.append(_DENOISE)
    default = DEFAULT_SHARPEN if preset in ("light", "film") else 0.0
    strength = default if sharpen is None else sharpen
    if strength > 0:
        filters.append(f"cas=strength={strength:g}:planes=1")  # planes=1: luma only
    return filters
