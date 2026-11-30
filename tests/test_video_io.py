import subprocess

import numpy as np

from colorizer.video import FrameWriter, cut_clip, ffmpeg_exe, probe, read_frames, read_yuv


def _make_clip(path, seconds=2, fps=10, audio=True):
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc=size=160x90:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    cmd += ["-vf", "format=gray,format=yuv420p", "-c:v", "libx264", "-g", str(fps)]
    if audio:
        cmd += ["-c:a", "aac"]
    subprocess.run([*cmd, str(path)], check=True)


def test_probe(tmp_path):
    clip = tmp_path / "in.mp4"
    _make_clip(clip)
    info = probe(clip)
    assert (info.width, info.height, info.fps, info.has_audio) == (160, 90, 10.0, True)
    assert 1.9 < info.duration < 2.2


def test_roundtrip_preserves_frames_and_audio(tmp_path):
    clip, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    _make_clip(clip)
    info = probe(clip)
    frames = list(read_frames(clip, info))
    assert len(frames) == 20 and frames[0].shape == (90, 160, 3)
    with FrameWriter(out, info.width, info.height, info.fps, audio_src=clip) as w:
        for f in frames:
            w.write(f)
    out_info = probe(out)
    assert out_info.has_audio
    assert len(list(read_frames(out, out_info))) == 20


def test_segment_read(tmp_path):
    clip = tmp_path / "in.mp4"
    _make_clip(clip, seconds=3, audio=False)
    info = probe(clip)
    assert len(list(read_frames(clip, info, start=1.0, duration=1.0))) == 10


def test_cut_clip(tmp_path):
    clip, cut = tmp_path / "in.mp4", tmp_path / "cut.mp4"
    _make_clip(clip, seconds=3)
    cut_clip(clip, cut, start=1.0, duration=1.0)
    assert 0.9 < probe(cut).duration < 1.6  # stream copy snaps to keyframes


def test_read_yuv_planes(tmp_path):
    clip = tmp_path / "in.mp4"
    _make_clip(clip, audio=False)
    info = probe(clip)
    frames = list(read_yuv(clip, info))
    assert len(frames) == 20
    y, u, v = frames[0]
    assert y.shape == (90, 160) and u.shape == v.shape == (45, 80)


def test_read_yuv_crops_odd_size(tmp_path):
    clip = tmp_path / "odd.mp4"
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc=size=161x91:rate=5:duration=1", "-pix_fmt", "yuv444p",
                    "-c:v", "libx264", str(clip)], check=True)
    y, u, v = next(read_yuv(clip, probe(clip)))
    assert y.shape == (90, 160) and u.shape == (45, 80)


def test_read_yuv_filters_keep_size_and_sharpen(tmp_path):
    """A blurred vertical edge gets steeper with the cas sharpen filter; size/count unchanged."""
    clip = tmp_path / "edge.mp4"
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "color=c=black:size=80x90:rate=10:duration=1", "-f", "lavfi",
                    "-i", "color=c=white:size=80x90:rate=10:duration=1",
                    "-filter_complex", "[0][1]hstack,gblur=sigma=3,format=yuv420p",
                    "-c:v", "libx264", "-crf", "0", str(clip)], check=True)
    info = probe(clip)
    plain = list(read_yuv(clip, info))
    sharp = list(read_yuv(clip, info, filters=["hqdn3d=2:0:4:0", "cas=strength=1:planes=1"]))
    assert len(sharp) == len(plain) == 10
    assert sharp[0][0].shape == plain[0][0].shape == (90, 160)
    grad = lambda y: float(np.abs(np.diff(y[45].astype(np.float32))).max())  # noqa: E731
    assert grad(sharp[5][0]) > grad(plain[5][0]) + 1


def test_yuv_writer_roundtrip(tmp_path):
    out = tmp_path / "o.mp4"
    with FrameWriter(out, 64, 32, 5, pix_fmt="yuv420p", encoder="x264") as w:
        for _ in range(5):
            w.write_yuv(np.full((32, 64), 120, np.uint8), np.full((16, 32), 90, np.uint8),
                        np.full((16, 32), 170, np.uint8))
    y, u, v = next(read_yuv(out, probe(out)))
    assert abs(int(y.mean()) - 120) <= 2 and abs(int(u.mean()) - 90) <= 2 and abs(int(v.mean()) - 170) <= 2
