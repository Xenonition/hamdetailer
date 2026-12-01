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

base, applied = pr.pick_base(det, None)
check(base is src and applied == [], "no previous output -> source")

last = {"run_id": "a", "image": out, "applied": [1, 2]}
base, applied = pr.pick_base(det, last)
check(base is out and applied == [1, 2], "output from this detection -> reused with its passes")
applied.append(3)
check(last["applied"] == [1, 2], "returned pass list is a copy")

base, _ = pr.pick_base(det, {"run_id": "b", "image": out, "applied": [1]})
check(base is src, "output from another detection -> source (stale guard)")

base, _ = pr.pick_base(det, {"run_id": "a", "image": np.zeros((32, 48, 3), np.uint8), "applied": [1]})
check(base is src, "same run_id but different size -> source")

base, _ = pr.pick_base({"source": src}, {"image": out, "applied": []})
check(base is src, "no run_id on either side -> source")

check(pr.passes_field([1, 2, 3, 3]) == "1, 2, 3, 3", "passes listed in run order")
check(pr.passes_field([]) == "", "no passes -> empty")

print("FAILED: " + "; ".join(FAILS) if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
