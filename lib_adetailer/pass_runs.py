"""Which image an ADetailer+ run starts from, and how its passes are recorded.

Kept free of WebUI imports so it can be tested standalone.
"""

from __future__ import annotations


def pick_base(detection_state: dict, last_output: dict | None):
    """Return ``(image, applied)`` for a single-pass run.

    The last output is reused only when it came from this same detection (same
    ``run_id`` and shape); otherwise the run starts from the detected source, so a
    stale output can never be painted with another image's masks.
    """
    src = detection_state["source"]
    if (
        last_output
        and last_output.get("run_id")
        and last_output.get("run_id") == detection_state.get("run_id")
        and getattr(last_output.get("image"), "shape", None) == src.shape
    ):
        return last_output["image"], list(last_output.get("applied", []))
    return src, []


def passes_field(applied: list[int]) -> str:
    """Pass numbers in the order they ran, e.g. ``1, 2, 3, 3`` (3 re-rolled once)."""
    return ", ".join(str(n) for n in applied)
