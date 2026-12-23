#!/usr/bin/env python3
import copy, json
from pathlib import Path

B = Path.home() / "Projects/riscv-accl-bench-2026-09-27"
R65 = B / "k1-prefetch-20261222-r65-final"
NEW = B / "k1-leftover-20261223-r66"
src_plan = json.loads((R65 / "plan.json").read_text())
by_id = {c["cell_id"]: c for c in src_plan["cells"]}
base8k = by_id["02-4B-p8192"]
zh4b = by_id["06-4B-zh-native-rs3"]
py4b = by_id["09-4B-py-native-rs3"]
zh2b = by_id["19-2B-zh-native-rs3"]

cells = []
port = 8611

def clone(src, cid, group, env_patch=None):
    global port
    c = copy.deepcopy(src)
    c["cell_id"] = cid
    c["group"] = group
    c["port"] = port
    port += 1
    env = dict(c.get("env_extra") or {})
    if env_patch:
        env.update(env_patch)
    c["env_extra"] = env
    return c

n = 0
for arm, spin in (("spin0", "0"), ("spin2000", "2000")):
    for r in (1, 2, 3):
        n += 1
        cells.append(clone(base8k, f"{n:02d}-4B-8k-{arm}-r{r}", f"V-8k-{arm}",
                           {"SPINE_K1_BARRIER_PREFILL_SPIN": spin}))

for tag, src in (("4B-zh", zh4b), ("4B-py", py4b), ("2B-zh", zh2b)):
    for r in (1, 2, 3):
        n += 1
        cells.append(clone(src, f"{n:02d}-{tag}-native-rs3-r{r}", "C-chat-repeat"))

plan = {"retry_count": src_plan.get("retry_count", 1), "cells": cells}
(NEW / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("cells", len(cells), [c["cell_id"] for c in cells])
