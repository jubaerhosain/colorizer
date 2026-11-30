"""`colorize` command: black-and-white video -> color video."""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .pipeline import keyframe_schedule
from .temporal import ChromaSmoother, SceneCutDetector, flicker_score
from .video import FrameWriter, even_size, ffmpeg_exe, pick_encoder, probe, read_yuv

_END = object()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="colorize", description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--model", default="large", help="large | tiny | artistic | <HF repo id>")
    p.add_argument("--size", type=int, default=384,
                   help="model input size: 512 best, 384 default (1.7x faster), 256 fastest")
    p.add_argument("--smooth", type=float, default=0.6, help="chroma EMA alpha in [0,1); 0 = off")
    p.add_argument("--warmth", type=float, default=8.0,
                   help="cream tint for near-white highlights (Lab b units); 0 = raw model, <0 = cooler")
    p.add_argument("--highlight-desat", type=float, default=0.6,
                   help="0..1: reduce color in near-white highlights (removes lavender/cyan whites)")
    p.add_argument("--cut-threshold", type=float, default=12.0, help="scene-cut sensitivity (mean |ΔL|)")
    p.add_argument("--stride", type=int, default=4,
                   help="run the model every N frames (+ every scene cut); interpolate between")
    p.add_argument("--batch", type=int, default=4, help="keyframes per model call (4 max on 4 GB VRAM)")
    p.add_argument("--half", action=argparse.BooleanOptionalAction, default=True,
                   help="fp16 autocast on CUDA (ignored on CPU)")
    p.add_argument("--encoder", choices=["auto", "nvenc", "x264"], default="auto",
                   help="auto = NVENC (GPU) when the ffmpeg/driver support it, else x264")
    p.add_argument("--start", type=float, default=None, help="start time in seconds")
    p.add_argument("--duration", type=float, default=None, help="seconds to process")
    p.add_argument("--side-by-side", action="store_true", help="output original | colorized")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--crf", type=int, default=18, help="quality (x264 -crf / nvenc -cq); lower = better")
    p.add_argument("--stats", type=Path, default=None, help="write JSON run stats here")
    return p


def run(args: argparse.Namespace) -> dict:
    from .model import (Colorizer, chroma_uv, gray_to_bgr, load_model, pick_device,  # torch
                        y_to_gray_small)

    info = probe(args.input)
    w, h = even_size(info)
    span = args.duration or max(info.duration - (args.start or 0), 0)
    total = int(round(span * info.fps)) or None
    encoder = pick_encoder(args.encoder)

    device = pick_device(args.device)
    t0 = time.time()
    model = load_model(args.model, device=device, threads=args.threads)
    colorizer = Colorizer(model, input_size=args.size, device=device, half=args.half)
    load_s = time.time() - t0
    print(f"model={args.model} device={device} fp16={colorizer.half} size={args.size} "
          f"stride={args.stride} batch={args.batch} encoder={encoder} ffmpeg={ffmpeg_exe()} "
          f"load={load_s:.1f}s input={w}x{h}@{info.fps}fps frames≈{total}", file=sys.stderr)

    smoother = ChromaSmoother(args.smooth)
    cut_detector = SceneCutDetector(args.cut_threshold)
    raw_seq: list[np.ndarray] = []
    smooth_seq: list[np.ndarray] = []
    cuts: list[bool] = []
    errors: list[BaseException] = []
    stop = threading.Event()

    # Reader thread: decode native YUV, make the small gray model input, detect scene cuts.
    in_q: queue.Queue = queue.Queue(maxsize=max(16, args.stride * args.batch * 2))

    def reader():
        try:
            for y, u, v in read_yuv(args.input, info, args.start, args.duration):
                if stop.is_set():
                    break
                gray = y_to_gray_small(y, args.size)
                # cut detector works on a 0..100 lightness-like scale
                cut = cut_detector(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                                   .astype(np.float32) * (100.0 / 255.0))
                in_q.put((gray, (y, u, v), cut))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            in_q.put(_END)

    def items():
        while (x := in_q.get()) is not _END:
            yield x

    def predict(grays: list[np.ndarray]) -> list[np.ndarray]:
        return colorizer.predict_ab_batch([gray_to_bgr(g) for g in grays])

    # Writer thread: temporal smoothing + low-res chroma + raw YUV to the encoder.
    out_q: queue.Queue = queue.Queue(maxsize=32)
    out_w = w * (2 if args.side_by_side else 1)
    writer = FrameWriter(args.output, out_w, h, info.fps,
                         audio_src=None if (args.no_audio or not info.has_audio) else args.input,
                         start=args.start, duration=args.duration, crf=args.crf,
                         pix_fmt="yuv420p", encoder=encoder)

    def write_loop():
        try:
            while (it := out_q.get()) is not _END:
                if it.cut:
                    smoother.reset()
                ab_s = smoother(it.ab)
                y, u0, v0 = it.payload
                u, v = chroma_uv(it.model_input, ab_s, u0.shape, args.warmth,
                                args.highlight_desat)
                if args.side_by_side:
                    y, u, v = np.hstack([y, y]), np.hstack([u0, u]), np.hstack([v0, v])
                writer.write_yuv(y, u, v)
                raw_seq.append(it.ab[::16, ::16].copy())
                smooth_seq.append(ab_s[::16, ::16].copy())
                cuts.append(it.cut)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            stop.set()
            while out_q.get() is not _END:  # drain so the producer never blocks
                pass

    threads = [threading.Thread(target=reader, daemon=True),
               threading.Thread(target=write_loop, daemon=True)]
    n_keys = 0
    t1 = time.time()
    for t in threads:
        t.start()
    try:
        for it in tqdm(keyframe_schedule(items(), predict, stride=args.stride, batch=args.batch),
                       total=total, unit="f", desc="colorizing"):
            n_keys += it.key
            out_q.put(it)
            if errors:
                break
    finally:
        stop.set()
        out_q.put(_END)
        threads[1].join()
        while threads[0].is_alive():  # unblock reader if it is waiting on a full queue
            try:
                in_q.get_nowait()
            except queue.Empty:
                threads[0].join(timeout=0.1)
        writer.close()
    if errors:
        raise errors[0]
    proc_s = time.time() - t1
    n = len(cuts)

    stats = {
        "input": str(args.input), "output": str(args.output), "model": args.model,
        "device": str(device), "size": args.size, "smooth": args.smooth,
        "stride": args.stride, "batch": args.batch, "half": colorizer.half, "encoder": encoder,
        "warmth": args.warmth, "highlight_desat": args.highlight_desat,
        "frames": n, "keyframes": n_keys, "fps": info.fps, "model_load_s": round(load_s, 1),
        "process_s": round(proc_s, 1), "s_per_frame": round(proc_s / max(n, 1), 3),
        "scene_cuts": int(sum(cuts[1:])),
        "flicker_raw": round(flicker_score(raw_seq, cuts), 3),
        "flicker_smoothed": round(flicker_score(smooth_seq, cuts), 3),
    }
    print(json.dumps(stats, indent=2), file=sys.stderr)
    if args.stats:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps(stats, indent=2))
    return stats


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        sys.exit(f"input not found: {args.input}")
    if args.stride < 1 or args.batch < 1:
        sys.exit("--stride and --batch must be >= 1")
    run(args)


if __name__ == "__main__":
    main()
