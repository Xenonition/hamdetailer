import math

import numpy as np


def dynamic_denoise_strength(
    denoise_power: float,
    denoise_strength: float,
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> float:
    assert len(bbox) == 4

    if np.isclose(denoise_power, 0.0) or len(bbox) != 4:
        return denoise_strength

    width, height = image_size

    image_pixels = width * height
    bbox_pixels = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

    normalized_area = bbox_pixels / image_pixels
    denoise_modifier = (1.0 - normalized_area) ** denoise_power

    return denoise_strength * denoise_modifier


class OptimalCropSize:

    @staticmethod
    def _round(v: int) -> int:
        return round(v / 64.0) * 64

    @staticmethod
    def strict(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
        assert len(bbox) == 4

        bbox_width = bbox[2] - bbox[0]
        bbox_height = bbox[3] - bbox[1]
        bbox_aspect_ratio = bbox_width / bbox_height

        target = 1024 * 1024
        w = math.sqrt(target * bbox_aspect_ratio)
        h = w / bbox_aspect_ratio

        return OptimalCropSize._round(w), OptimalCropSize._round(h)

    @staticmethod
    def free(
        inpaint_width: int, inpaint_height: int, bbox: tuple[int, int, int, int]
    ) -> tuple[int, int]:
        assert len(bbox) == 4

        bbox_width = bbox[2] - bbox[0]
        bbox_height = bbox[3] - bbox[1]
        bbox_aspect_ratio = bbox_width / bbox_height

        target = inpaint_width * inpaint_height
        w = math.sqrt(target * bbox_aspect_ratio)
        h = w / bbox_aspect_ratio

        return OptimalCropSize._round(w), OptimalCropSize._round(h)


def padding_for_factor(
    bbox: tuple[int, int, int, int],
    factor: float,
    proc_width: int,
    proc_height: int,
) -> int:
    """'Only masked' padding (px, every side) that makes the crop `factor` x the
    masked area's box (by area), as Impact's crop_factor does in ComfyUI.

    Capped so the crop, after WebUI widens it to the processing aspect ratio
    (masking.expand_crop_region), takes no more source pixels than the redraw
    has (proc_width x proc_height): a large face gets less context instead of
    being shrunk for the redraw. A box already over that gets 0 padding (WebUI
    then shrinks it to the redraw size and scales it back).
    """
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    if factor <= 1.0:
        return 0
    # (bw + 2p)(bh + 2p) = factor^2 * bw * bh
    s = bw + bh
    want = (-s + math.sqrt(s * s - 4 * bw * bh * (1 - factor * factor))) / 4

    ratio = proc_width / proc_height
    budget = proc_width * proc_height

    def taken(p: float) -> float:  # source pixels after the aspect widening
        cw, ch = bw + 2 * p, bh + 2 * p
        return cw * cw / ratio if cw / ch > ratio else ch * ch * ratio

    if taken(want) <= budget:
        return int(want)
    lo, hi = 0.0, want
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if taken(mid) <= budget else (lo, mid)
    return int(lo)


def factor_padding(mask, px_padding: int, width: int, height: int, factor, who: str) -> int:
    """The "only masked" padding to use: `px_padding`, or with the "Padding as a
    multiple of the detection" setting (`factor`) above 1, padding_for_factor
    on the mask's box (`mask`: a PIL image)."""
    factor = float(factor or 0)
    box = mask.getbbox() if factor > 1.0 and mask is not None else None
    if box is None:
        return px_padding
    pad = padding_for_factor(box, factor, width, height)
    print(f"[{who}] padding x{factor:g}: mask box {box[2] - box[0]}x{box[3] - box[1]} -> {pad} px "
          f"(redraw {width}x{height}; replaces {px_padding} px)")
    return pad
