"""Runs the tiny DDColor model on a 1-second synthetic clip (needs cached HF weights)."""
import json
import subprocess

import cv2
import numpy as np

from colorizer.cli import main
from colorizer.video import ffmpeg_exe, probe, read_frames


def test_colorize_tiny_clip(tmp_path):
    src, out, stats = tmp_path / "bw.mp4", tmp_path / "color.mp4", tmp_path / "stats.json"
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "smptebars=size=192x108:rate=8:duration=1",
                    "-f", "lavfi", "-i", "sine=duration=1",
                    "-vf", "format=gray,format=yuv420p", "-c:v", "libx264", "-c:a", "aac",
                    str(src)], check=True)
    main([str(src), "-o", str(out), "--model", "tiny", "--size", "256", "--stats", str(stats)])

    info = probe(out)
    assert (info.width, info.height, info.has_audio) == (192, 108, True)
    frames = list(read_frames(out, info))
    assert len(frames) == 8
    sat = cv2.cvtColor(frames[4], cv2.COLOR_BGR2HSV)[:, :, 1]
    assert float(np.mean(sat)) > 5, "output should contain color"
    s = json.loads(stats.read_text())
    assert s["frames"] == 8 and s["flicker_smoothed"] <= s["flicker_raw"] + 1e-6


def test_colorize_with_stride_and_batch(tmp_path):
    src, out, stats = tmp_path / "bw.mp4", tmp_path / "color.mp4", tmp_path / "stats.json"
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=192x108:rate=10:duration=1",
                    "-vf", "format=gray,format=yuv420p", "-c:v", "libx264", str(src)], check=True)
    main([str(src), "-o", str(out), "--model", "tiny", "--size", "256",
          "--stride", "3", "--batch", "2", "--no-audio", "--stats", str(stats)])
    s = json.loads(stats.read_text())
    assert s["frames"] == 10
    assert s["keyframes"] < s["frames"]
    assert len(list(read_frames(out, probe(out)))) == 10


def test_colorize_flow_off_unguided_side_by_side(tmp_path):
    """Plain per-pixel smoothing, bilinear chroma, side-by-side output, one worker."""
    src, out, stats = tmp_path / "bw.mp4", tmp_path / "color.mp4", tmp_path / "stats.json"
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=192x108:rate=8:duration=1",
                    "-vf", "format=gray,format=yuv420p", "-c:v", "libx264", str(src)], check=True)
    main([str(src), "-o", str(out), "--model", "tiny", "--size", "256", "--flow", "off",
          "--guide-radius", "0", "--side-by-side", "--workers", "1", "--no-audio",
          "--stats", str(stats)])
    info = probe(out)
    assert (info.width, info.height) == (384, 108)
    s = json.loads(stats.read_text())
    assert s["frames"] == 8 and s["smooth"] == 0.6 and s["flicker_warped"] is not None
