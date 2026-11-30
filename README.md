# colorizer

Turn a black-and-white video into a color video, locally and for free, using the
[DDColor](https://github.com/piddnad/DDColor) model plus temporal smoothing to keep colors steady.

![Before/after: San Francisco's Market Street in 1906, original black-and-white on the left, colorized on the right](docs/demo_market_street_1906.jpg)

<sub>*A Trip Down Market Street* (1906), Library of Congress print, public domain
([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:A_Trip_Down_Market_Street_(Library_of_Congress_Print).webm)).
Colorized with the default settings: `uv run colorize market_street.webm -o out.mp4`.</sub>

Measured on a laptop with a Ryzen 7 4800H and an RTX 3050 Laptop GPU (4 GB): a **2h16m, 1080p film
colorized in 1 h 15 min** (about 46 frames/s), with the original audio kept.

---

## 1. One-time setup

### Requirements
- Python 3.10–3.13 and [`uv`](https://docs.astral.sh/uv/) (uv fetches a suitable Python by itself if needed)
- `git`
- An NVIDIA GPU is strongly recommended (driver ≥ ~580 for CUDA 13). CPU works too, roughly 10–20× slower.
- About 10 GB free disk per 2 hours of 1080p output

Tested on Ubuntu 24.04 with an RTX 3050 Laptop GPU (Python 3.11, CUDA) and with Python 3.12 (CPU).
Windows and macOS should work (macOS runs on the CPU) but are untested.

### Steps
```bash
git clone https://github.com/jubaerhosain/colorizer && cd colorizer

# 1. DDColor model code, pinned to the tested commit
#    (weights download automatically on first run, ~900 MB)
git clone https://github.com/piddnad/DDColor third_party/DDColor
git -C third_party/DDColor checkout 2adb63f2656ac41cbdf7b894cddd94121a3faf13

# 2. Python dependencies. Pick ONE PyTorch flavor:
uv sync --extra cu130     # NVIDIA GPU (Linux/Windows), ~3 GB download
uv sync --extra cpu       # no NVIDIA GPU, or macOS, ~200 MB download

# 3. Optional: system ffmpeg, so encoding can run on the GPU (NVENC).
#    Without it, a bundled ffmpeg is used and encoding runs on the CPU (x264).
sudo apt install ffmpeg   # Debian/Ubuntu; macOS: brew install ffmpeg
```

### Check the GPU works
```bash
nvidia-smi                                   # should list your GPU
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
If `nvidia-smi` says it *couldn't communicate with the NVIDIA driver*, the driver's kernel module
is missing for your running kernel (common right after a kernel update on Ubuntu):
```bash
sudo apt install linux-modules-nvidia-<driver>-open-$(uname -r)   # e.g. <driver> = 595
sudo modprobe nvidia        # or reboot
```

---

## 2. Colorize a full video

### Quick start
```bash
uv run colorize input.mp4 -o output/input_color.mp4
```
That's it: GPU, half precision, NVENC (if available) and the original audio are all automatic.

### Recommended workflow
1. **Test on a short piece first** (1 minute or less) to check the look:
   ```bash
   uv run colorize input.mp4 -o output/test.mp4 --start 600 --duration 30 --side-by-side
   ```
   `--side-by-side` puts the original and the colorized version next to each other.
   `--start` and `--duration` are in seconds.
2. **Adjust if needed** (see [Tuning the look](#tuning-the-look)) and repeat step 1.
3. **Run the full video**, in the background so it survives closing the terminal:
   ```bash
   nohup uv run colorize input.mp4 -o output/input_color.mp4 \
         --stats output/input_color.json > output/input_color.log 2>&1 &
   ```
4. **Watch progress**:
   ```bash
   tail -c 200 output/input_color.log    # progress bar with ETA
   watch -n 2 nvidia-smi                 # GPU load, memory, temperature
   ```
5. When it finishes, `output/input_color.json` holds the run stats (frames, time, scene cuts, flicker).
   `flicker_warped` measures color change on moving objects (lower = steadier); compare it with
   `flicker_warped_raw` (the model's own output).

### Before a long run
- **Plug in the laptop and turn off sleep/suspend.** Runs **cannot resume**: an interruption means
  starting over.
- **Check disk space:** NVENC output is about **4.5 GB per hour** of 1080p (`df -h .`).
- After the last frame, ffmpeg rewrites the file once so it can start playing immediately. This
  takes 1–2 minutes on a large file. Let it finish.
- To limit the risk on very long videos, colorize in chunks and join them (see
  [Chunked runs](#chunked-runs)).

### Expected time (1080p, 25 fps, RTX 3050 Laptop)

| Settings | Speed | 2-hour film |
|---|---|---|
| Defaults (`--size 384 --stride 4`) | ~40 frames/s | **~1.3 h** |
| Defaults + `--restore film` | ~36 frames/s | ~1.5 h |
| Defaults + `--restore ai` | ~4.5 frames/s | ~11 h (meant for short clips) |
| More color detail (`--size 512`) | ~25 frames/s | ~2 h |
| Best quality (`--size 512 --stride 3`) | ~19 frames/s | ~3 h (estimate) |
| CPU only, defaults | ~2–3 frames/s | ~day (estimate) |

---

## 3. Options

| Option | Default | What it does |
|---|---|---|
| `--model` | `large` | `large` (best), `tiny` (faster, weaker color), `artistic` (more vivid) |
| `--size` | `384` | Model input resolution. `512` = most accurate, `256` = fastest. Output resolution is never reduced. |
| `--stride` | `4` | Run the model on every Nth frame (plus every scene cut) and blend color in between. Higher = faster *and* steadier. Too high may lag on fast motion. |
| `--smooth` | `0.9` | Temporal color smoothing, 0 to just below 1 (default `0.6` with `--flow off`). The previous frame's color is carried along the motion (optical flow) wherever the tracking is reliable; new or uncovered areas take the model's color at once. Higher = steadier. `0` = off. |
| `--flow` | `fast` | Motion tracking quality: `ultrafast`, `fast`, `medium`, or `off` (old per-pixel smoothing, no motion tracking). |
| `--guide-radius` | `4` | Color edges follow the full-resolution picture (luma-guided upsampling). `0` = plain blurry upscaling. |
| `--guide-eps` | `0.01` | Edge sensitivity of the above. Lower = crisper color edges but more film grain in the color; higher = smoother. |
| `--saturation` | `1.0` | Color strength, e.g. `1.2` for more vivid colors. |
| `--restore` | `off` | Clean up the black-and-white picture before colorizing (the output keeps its detail, so this is what makes the output sharper): `light` = sharpen, `film` = gentle grain reduction, then sharpen, `ai` = AI restoration (Real-ESRGAN, BSD-3): much sharper and cleaner, but ~10× slower; flat areas can look slightly "painted". Weights (~10 MB) download to `~/.cache/colorizer` on first use; peak GPU memory ~2.8 GB in total (tested at 1440×1080). |
| `--ai-denoise` | `0.5` | With `--restore ai`: grain removal 0–1. Higher = cleaner but flatter texture. |
| `--sharpen` | preset | Sharpening strength 0–1 (overrides the `--restore` preset; `0` = none). |
| `--deflicker` | off | Evens out frame-to-frame brightness pumping in very old footage. Can dim fades on normal films. |
| `--warmth` | `8` | Cream tint for near-white areas. `0` = raw model, higher = creamier whites. |
| `--highlight-desat` | `0.6` | Removes stray color from near-white highlights (0–1). |
| `--cut-threshold` | `12` | Scene-cut sensitivity. Lower = detects more cuts. |
| `--start`, `--duration` | – | Process only a segment (seconds). |
| `--side-by-side` | off | Output original \| colorized. With `--restore`, the left half shows the cleaned-up original. |
| `--encoder` | `auto` | `nvenc` (GPU), `x264` (CPU), or `auto`. |
| `--crf` | `18` | Video quality, lower = better and bigger. `20–23` gives noticeably smaller files. |
| `--batch` | `4` | Frames per GPU call. 4 is the maximum that fits in 4 GB VRAM at 512. |
| `--device` | auto | `cuda` or `cpu`. |
| `--workers` | `3` | CPU threads for color conversion. |
| `--no-audio` | off | Drop the audio track. |
| `--stats FILE` | – | Write run statistics as JSON. |

### Tuning the look
- **Whites look lavender/blue?** Raise `--warmth` (e.g. `12`) or `--highlight-desat` (e.g. `0.8`).
- **Colors too yellow in bright areas?** Lower `--warmth` (e.g. `3`, or `0`).
- **Colors flicker?** Raise `--smooth` (e.g. `0.95`) or try `--flow medium`.
- **Colors look washed out?** Try `--saturation 1.2`.
- **Color bleeds over edges / looks blurry?** Lower `--guide-eps` (e.g. `0.003`) or try `--size 512`.
- **Output looks soft or grainy?** Try `--restore film`. Looks waxy → `--restore light`. White halos on
  edges → `--sharpen 0.2`. Brightness pumps (very old film) → add `--deflicker`. Maximum sharpness for a short clip → `--restore ai`
  (too plastic → `--ai-denoise 0.3`; still grainy → `0.8`). Sharpening cannot bring back
  detail the source never had (e.g. an old SD transfer scaled up to 1080p); it only firms up edges.
- **Colors bleed after a fast camera move?** Lower `--stride` (e.g. `2`).
- **Colors leak across a scene change?** Lower `--cut-threshold` (e.g. `8`).
- **Best possible quality, time is no issue:** `--size 512 --stride 3`.

---

## 4. Chunked runs

For very long videos, or when the laptop might be interrupted, process 30-minute chunks:

```bash
IN=input.mp4
mkdir -p output/chunks
for start in 0 1800 3600 5400 7200; do
  uv run colorize "$IN" -o output/chunks/part_$start.mp4 --start $start --duration 1800
done

# join without re-encoding
ls output/chunks/part_*.mp4 | sort -t_ -k2 -n | sed "s/.*/file '&'/; s#output/chunks/##" > output/chunks/list.txt
ffmpeg -f concat -safe 0 -i output/chunks/list.txt -c copy output/input_color.mp4
```
If a chunk fails, re-run only that chunk. Expect a tiny color jump at each chunk boundary,
because smoothing restarts there.

---

## 5. Smaller output file

NVENC files are about twice the size of x264 at the same setting. To shrink a finished video
without changing its colors (CPU, slow):
```bash
ffmpeg -i output/input_color.mp4 -c:v libx264 -preset slow -crf 20 -c:a copy output/input_color_small.mp4
```
Or colorize with `--crf 22` in the first place.

---

## 6. How it works

1. ffmpeg decodes the video as native **YUV**: brightness (Y) plus color (U/V).
2. **Y is kept untouched** at full resolution, so detail and sharpness are exactly the original's.
3. A small grayscale copy goes to **DDColor**, which predicts color (Lab *ab*) for every Nth frame
   and every scene cut. Frames in between get linearly blended color.
4. Color is **smoothed over time** (reset at scene cuts), adjusted in highlights, converted to U/V
   at half resolution (4:2:0), and recombined with the original Y.
5. NVENC (or x264) encodes the result, and the original audio is copied in.

Decoding, the model and encoding run on separate threads, so the GPU stays busy.

```
src/colorizer/
  cli.py        command-line entry point, threads, stats
  model.py      DDColor loading, batched fp16 inference, YUV color math
  pipeline.py   keyframe scheduling (stride, batching, interpolation)
  temporal.py   color smoothing, scene-cut detection, flicker metric
  video.py      ffmpeg I/O (YUV/BGR pipes, NVENC/x264, audio)
tests/          unit + end-to-end tests
```

---

## 7. Tests

Run one file at a time (the full suite at once can exhaust memory on a laptop):
```bash
uv run pytest -q tests/test_temporal.py
uv run pytest -q tests/test_pipeline.py
uv run pytest -q tests/test_color.py
uv run pytest -q tests/test_video_io.py
uv run pytest -q tests/test_end_to_end.py   # needs the tiny model (downloads on first run)
```

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `nvidia-smi` can't talk to the driver | Install the driver module for your kernel (see [setup](#check-the-gpu-works)) and reboot. |
| `torch.cuda.is_available()` is `False` | CPU build installed: run `uv sync --extra cu130`. Still `False`? Your NVIDIA driver is too old for CUDA 13: update it. |
| `Driver does not support the required nvenc API version` | ffmpeg is newer than your driver. Use Ubuntu's ffmpeg (`sudo apt install ffmpeg`) or `--encoder x264`. |
| `CUDA out of memory` | Lower `--batch` (2) or `--size` (384/256). Close other GPU apps. |
| `No preset version installed for command uv` (asdf) | Call uv directly: `~/.local/bin/uv run colorize ...` |
| Model download hangs at 0 bytes | `HF_HUB_DISABLE_XET=1 uv run colorize ...` |
| Channel logos/overlays get recolored | Expected: everything in the frame is recolored. |

## License
MIT, see [LICENSE](LICENSE).

## Credits
Colorization model: [DDColor](https://github.com/piddnad/DDColor) (Kang et al., ICCV 2023), Apache-2.0.
