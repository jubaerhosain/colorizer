"""Keyframe scheduling: run the model on every Nth frame (and every scene cut) in batches,
then linearly interpolate chroma for the frames in between.

Frame order is preserved. Memory is bounded: at most ~stride*batch frames are buffered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

import numpy as np


@dataclass
class Item:
    model_input: np.ndarray    # what the model sees (small grayscale frame)
    payload: object            # carried through untouched (full-res planes, etc.)
    cut: bool                  # first frame of a new scene
    key: bool                  # model runs on this frame
    ab: np.ndarray | None = field(default=None, repr=False)


def keyframe_schedule(
    items: Iterable[tuple[np.ndarray, object, bool]],
    predict_batch: Callable[[list[np.ndarray]], list[np.ndarray]],
    stride: int = 1,
    batch: int = 1,
) -> Iterator[Item]:
    """items yields (model_input, payload, is_cut). Yields Items in order with .ab filled."""
    if stride < 1 or batch < 1:
        raise ValueError("stride and batch must be >= 1")

    buf: list[Item] = []
    anchor: Item | None = None     # last emitted keyframe (interpolation start)
    since_key = 0

    def pending_keys() -> int:
        return sum(1 for it in buf if it.key and it.ab is None)

    def flush(final: bool) -> Iterator[Item]:
        nonlocal anchor, buf
        todo = [it for it in buf if it.key and it.ab is None]
        if todo:
            for it, ab in zip(todo, predict_batch([it.model_input for it in todo])):
                it.ab = ab
        key_pos = [i for i, it in enumerate(buf) if it.key]
        # Non-final: emit through the last keyframe; frames after it wait for the next key.
        end = len(buf) if final else (key_pos[-1] + 1 if key_pos else 0)

        prev = anchor
        prev_i = -1  # buffer index of prev (anchor sits just before the buffer)
        gap_start = 0
        for i in range(end):
            it = buf[i]
            if it.key:
                # fill the gap (gap_start..i-1) between prev and this key
                _fill(buf[gap_start:i], prev, it, prev_i, i)
                prev, prev_i, gap_start = it, i, i + 1
        _fill(buf[gap_start:end], prev, None, prev_i, None)  # trailing frames: hold

        out, buf = buf[:end], buf[end:]
        if out:
            last_key = next((it for it in reversed(out) if it.key), None)
            if last_key is not None:
                anchor = last_key
        yield from out

    first = True
    for model_input, payload, cut in items:
        if cut or first:
            is_key = True
        else:
            since_key += 1
            is_key = since_key >= stride
        if is_key:
            since_key = 0
        first = False
        buf.append(Item(model_input, payload, cut, is_key))
        if pending_keys() >= batch:
            yield from flush(final=False)
    yield from flush(final=True)


def _fill(gap: list[Item], prev: Item | None, nxt: Item | None, prev_i: int, next_i: int | None):
    """Assign ab to non-key frames between two keyframes."""
    if not gap:
        return
    if prev is None:  # no earlier key (only possible if stream starts without one) -> use next
        for it in gap:
            it.ab = nxt.ab
        return
    if nxt is None or nxt.cut:  # no following key in this scene -> hold previous color
        for it in gap:
            it.ab = prev.ab
        return
    span = next_i - prev_i
    for k, it in enumerate(gap, start=1):
        t = k / span
        it.ab = (1.0 - t) * prev.ab + t * nxt.ab
