"""pick_base / passes_field (lib_adetailer/pass_runs.py). No WebUI needed:

    uv run --no-project --with numpy python tests/test_pass_runs.py
"""

import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pass_runs", os.path.join(HERE, "..", "lib_adetailer", "pass_runs.py"))
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)
FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


src = np.zeros((64, 48, 3), np.uint8)
out = np.full((64, 48, 3), 7, np.uint8)
det = {"source": src, "run_id": "a"}

base, applied, undo = pr.pick_base(det, None, 0)
check(base is src and applied == [] and undo == {}, "no previous output -> source")

last = {"run_id": "a", "image": out, "applied": [1, 2]}
base, applied, _ = pr.pick_base(det, last, 2)
check(base is out and applied == [1, 2], "output from this detection, pass not run yet -> output as is")
applied.append(3)
check(last["applied"] == [1, 2], "returned pass list is a copy")

base, *_ = pr.pick_base(det, {"run_id": "b", "image": out, "applied": [1]}, 0)
check(base is src, "output from another detection -> source (stale guard)")
base, *_ = pr.pick_base(det, {"run_id": "a", "image": np.zeros((32, 48, 3), np.uint8), "applied": [1]}, 0)
check(base is src, "same run_id but different size -> source")
base, *_ = pr.pick_base({"source": src}, {"image": out, "applied": []}, 0)
check(base is src, "no run_id on either side -> source")

# Re-roll: pass 0 painted the top-left, pass 1 the bottom-right; re-rolling pass 0
# restores only pass 0's pixels and keeps pass 1's.
undo = {}
img0 = src.copy()
img1 = img0.copy(); img1[:10, :10] = 50
pr.record(undo, 0, img0, img1)
img2 = img1.copy(); img2[50:, 40:] = 90
pr.record(undo, 1, img1, img2)
last = {"run_id": "a", "image": img2, "applied": [1, 2], "undo": undo}
base, applied, u = pr.pick_base(det, last, 0)
check((base[:10, :10] == 0).all(), "re-roll undoes the pass's own pixels")
check((base[50:, 40:] == 90).all(), "re-roll keeps other passes' pixels")
check(u is not undo and set(u) == {0, 1}, "undo map is copied, records kept")
check((last["image"][:10, :10] == 50).all(), "last output left untouched")

# Partial change in one channel still counts as changed.
undo = {}
a = src.copy(); b = a.copy(); b[5, 5, 2] = 1
pr.record(undo, 3, a, b)
check(undo[3][0].sum() == 1 and undo[3][0][5, 5], "single-channel change is recorded")
pr.record(undo, 3, a, np.zeros((10, 10, 3), np.uint8))
check(3 not in undo, "size mismatch drops the record instead of storing a bad one")

check(pr.passes_field([1, 2, 3, 3]) == "1, 2, 3, 3", "passes listed in run order")
check(pr.passes_field([]) == "", "no passes -> empty")

print("FAILED: " + "; ".join(FAILS) if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
