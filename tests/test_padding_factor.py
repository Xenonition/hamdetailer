"""padding_for_factor / factor_padding (lib_adetailer/opts.py). No WebUI needed:

    uv run --no-project --with numpy --with pillow python tests/test_padding_factor.py
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("opts", os.path.join(HERE, "..", "lib_adetailer", "opts.py"))
opts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opts)
pf = opts.padding_for_factor
FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def taken(bbox, p, w, h):
    bw, bh = bbox[2] - bbox[0] + 2 * p, bbox[3] - bbox[1] + 2 * p
    r = w / h
    return bw * bw / r if bw / bh > r else bh * bh * r


p = pf((0, 0, 100, 100), 3.0, 1024, 1024)
check(p == 100, f"square 100 px face, x3: 100 px each side -> 300 px crop ({p})")
p = pf((0, 0, 200, 100), 2.0, 1024, 1024)
check(abs((200 + 2 * p) * (100 + 2 * p) - 4 * 200 * 100) < 1200, f"non-square box: crop area = factor^2 x box ({p})")
check(pf((0, 0, 100, 100), 1.0, 1024, 1024) == 0, "factor 1: no padding")

big = (0, 0, 600, 600)
p = pf(big, 3.0, 896, 1152)
check(p < 600 and taken(big, p, 896, 1152) <= 896 * 1152, f"600 px face, x3, 896x1152 redraw: capped ({p} px, {taken(big, p, 896, 1152) / 1e6:.2f} MP)")
check(taken(big, p + 2, 896, 1152) > 896 * 1152, "cap uses the whole budget")
check(pf((0, 0, 1200, 1200), 3.0, 896, 1152) == 0, "box already over the redraw size: no padding")

from PIL import Image  # noqa: E402

m = Image.new("L", (1000, 1000))
m.paste(255, (450, 450, 550, 550))
check(opts.factor_padding(m, 32, 1024, 1024, 0, "test") == 32, "setting 0: the px padding")
check(opts.factor_padding(m, 32, 1024, 1024, 3.0, "test") == 100, "setting 3: from the mask's box")
check(opts.factor_padding(Image.new("L", (64, 64)), 32, 1024, 1024, 3.0, "test") == 32, "empty mask: the px padding")

print("\nFAILS:", FAILS or "none")
sys.exit(1 if FAILS else 0)
