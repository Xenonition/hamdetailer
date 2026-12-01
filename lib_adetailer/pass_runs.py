"""Which image an ADetailer+ run starts from, and how its passes are recorded.

Kept free of WebUI imports so it can be tested standalone.

A single-pass run is a *re-roll*: it undoes that pass's previous result (if the
last output has one) and inpaints the pass again, leaving the other passes'
regions alone. Each run records ``undo[idx] = (changed, before)`` — the pixels
the pass changed and what they were before it ran.
"""

from __future__ import annotations

import numpy as np


def pick_base(detection_state: dict, last_output: dict | None, idx: int):
    """Return ``(image, applied, undo)`` for a single run of pass *idx*.

    The last output is reused only when it came from this same detection (same
    ``run_id`` and shape); otherwise the run starts from the detected source, so a
    stale output can never be painted with another image's masks. When pass *idx*
    already ran on that output, its pixels are first put back as they were before.
    """
    src = detection_state["source"]
    if not (
        last_output
        and last_output.get("run_id")
        and last_output.get("run_id") == detection_state.get("run_id")
        and getattr(last_output.get("image"), "shape", None) == src.shape
    ):
        return src, [], {}
    image = last_output["image"]
    undo = dict(last_output.get("undo") or {})
    rec = undo.get(idx)
    if rec is not None:
        changed, before = rec
        image = np.where(changed[..., None], before, image)
    return image, list(last_output.get("applied", [])), undo


def record(undo: dict, idx: int, before: np.ndarray, after: np.ndarray) -> None:
    """Remember what pass *idx* changed, so a later re-roll can undo it."""
    if before.shape != after.shape:
        undo.pop(idx, None)
        return
    changed = np.any(before != after, axis=-1)
    undo[idx] = (changed, before)


def passes_field(applied: list[int]) -> str:
    """Pass numbers in the order they ran, e.g. ``1, 2, 3, 3`` (3 re-rolled once)."""
    return ", ".join(str(n) for n in applied)
