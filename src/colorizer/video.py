"""Video I/O over ffmpeg pipes.

ffmpeg binary: $COLORIZER_FFMPEG, else a system `ffmpeg` on PATH, else the static build
bundled with imageio-ffmpeg. Frames can be streamed as BGR or as native YUV 4:2:0 planes.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import imageio_ffmpeg


@functools.cache
def ffmpeg_exe() -> str:
    return os.environ.get("COLORIZER_FFMPEG") or shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


@functools.cache
def nvenc_available() -> bool:
    """True if this ffmpeg can actually open h264_nvenc with the installed driver."""
    try:
        r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=black:s=256x256:d=0.1", "-c:v", "h264_nvenc",
                            "-f", "null", "-"], capture_output=True, timeout=30)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def pick_encoder(choice: str = "auto") -> str:
    if choice == "auto":
        return "nvenc" if nvenc_available() else "x264"
    if choice == "nvenc" and not nvenc_available():
        raise RuntimeError(f"h264_nvenc is not usable with {ffmpeg_exe()} "
                           "(try `sudo apt install ffmpeg`, or --encoder x264)")
    return choice
@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    out = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True, text=True,
    ).stderr
    vid = re.search(r"Stream #.*Video:.*?(\d{2,5})x(\d{2,5})", out)
    if not vid:
        raise ValueError(f"No video stream found in {path}")
    fps_m = re.search(r"([\d.]+) fps", out)
    dur_m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    duration = 0.0
    if dur_m:
        h, m, s = dur_m.groups()
        duration = int(h) * 3600 + int(m) * 60 + float(s)
    return VideoInfo(
        width=int(vid.group(1)),
        height=int(vid.group(2)),
        fps=float(fps_m.group(1)) if fps_m else 25.0,
        duration=duration,
        has_audio=bool(re.search(r"Stream #.*Audio:", out)),
    )


def _seek_args(start: float | None, duration: float | None) -> list[str]:
    args: list[str] = []
    if start:
        args += ["-ss", f"{start:.3f}"]
    if duration:
        args += ["-t", f"{duration:.3f}"]
    return args


def read_frames(path: str | Path, info: VideoInfo, start: float | None = None,
                duration: float | None = None) -> Iterator[np.ndarray]:
    """Yield uint8 BGR frames (H, W, 3) streamed from ffmpeg."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
           *_seek_args(start, None), "-i", str(path), *_seek_args(None, duration),
           "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    yield from _stream(cmd, info.width * info.height * 3,
                       lambda b: np.frombuffer(b, np.uint8).reshape(info.height, info.width, 3))


def even_size(info: VideoInfo) -> tuple[int, int]:
    """4:2:0 needs even dimensions; odd sources lose their last row/column."""
    return info.width & ~1, info.height & ~1


def read_yuv(path: str | Path, info: VideoInfo, start: float | None = None,
             duration: float | None = None,
             filters: list[str] | None = None) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield native (Y, U, V) uint8 planes: Y is (H, W), U/V are (H/2, W/2). No color conversion.
    filters: extra size-preserving ffmpeg -vf filters (e.g. restoration), applied after the crop."""
    w, h = even_size(info)
    chain = [f"crop={w}:{h}:0:0"] if (w, h) != (info.width, info.height) else []
    chain += filters or []
    vf = ["-vf", ",".join(chain)] if chain else []
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
           *_seek_args(start, None), "-i", str(path), *_seek_args(None, duration),
           *vf, "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    ys, cs = w * h, (w // 2) * (h // 2)

    def split(b: bytes):
        a = np.frombuffer(b, np.uint8)
        return (a[:ys].reshape(h, w),
                a[ys:ys + cs].reshape(h // 2, w // 2),
                a[ys + cs:].reshape(h // 2, w // 2))

    yield from _stream(cmd, ys + 2 * cs, split)


def _stream(cmd: list[str], frame_bytes: int, convert):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * 2)
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield convert(buf)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


class FrameWriter:
    """Pipe raw frames (bgr24, or yuv420p planes) into ffmpeg; optionally mux source audio.

    encoder: "x264" (CPU, -crf) or "nvenc" (GPU, constant-quality -cq at the same number).
    """

    def __init__(self, out_path: str | Path, width: int, height: int, fps: float,
                 audio_src: str | Path | None = None, start: float | None = None,
                 duration: float | None = None, crf: int = 18, preset: str = "medium",
                 pix_fmt: str = "bgr24", encoder: str = "x264",
                 filters: list[str] | None = None):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        self.pix_fmt = pix_fmt
        # Tag the raw input itself as BT.709 limited range so ffmpeg passes YUV through
        # untouched (tagging only the output makes it insert a colorspace conversion).
        tags = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
                "-color_trc", "bt709"]
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{width}x{height}",
               "-r", f"{fps}", *(tags if pix_fmt == "yuv420p" else []), "-i", "-"]
        if audio_src:
            cmd += [*_seek_args(start, duration), "-i", str(audio_src),
                    "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]
        if filters:  # size-preserving filters on the frames before encoding
            cmd += ["-vf", ",".join(filters)]
        if encoder == "nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq",
                    "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        else:
            cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                    "-x264-params", "chroma-qp-offset=-2"]  # more bits for color
        cmd += ["-pix_fmt", "yuv420p", *tags, "-movflags", "+faststart", "-shortest", str(out_path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_bgr: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())

    def write_yuv(self, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        for plane in (y, u, v):
            self.proc.stdin.write(np.ascontiguousarray(plane, np.uint8).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encoder exited with code {self.proc.returncode}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def cut_clip(src: str | Path, dst: str | Path, start: float, duration: float) -> None:
    """Stream-copy a segment (no re-encode). Cuts snap to the nearest keyframe."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{start}", "-i", str(src), "-t", f"{duration}",
                    "-c", "copy", "-avoid_negative_ts", "make_zero", str(dst)], check=True)
