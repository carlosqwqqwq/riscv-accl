#!/usr/bin/env python3
import copy, json
from pathlib import Path

B = Path.home() / "Projects/riscv-accl-bench-2026-09-27"
R65 = B / "k1-prefetch-20261222-r65-final"
src_plan = json.loads((R65 / "plan.json").read_text())
by_id = {c["cell_id"]: c for c in src_plan["cells"]}
bases = {
    "4B-zh": by_id["06-4B-zh-native-rs3"],
    "4B-py": by_id["09-4B-py-native-rs3"],
    "2B-zh": by_id["19-2B-zh-native-rs3"],
}
variants = [
    ("default", None, None),
    ("v8", "8", None),
    ("mtp1", None, "1"),
    ("v8-mtp1", "8", "1"),
]
cells = []
port = 8811
n = 0
for tag, base in bases.items():
    for vname, verify, mtp in variants:
        for r in (1, 2, 3):
            n += 1
            c = copy.deepcopy(base)
            c["cell_id"] = f"{n:02d}-{tag}-{vname}-r{r}"
            c["group"] = f"C-{tag}-{vname}"
            c["port"] = port
            port += 1
            env = dict(c.get("env_extra") or {})
            if verify is None:
                env.pop("SPINE_K1_SPLIT_VERIFY", None)
            else:
                env["SPINE_K1_SPLIT_VERIFY"] = verify
            if mtp is None:
                env.pop("SPINE_K1_SPLIT_MTP", None)
            else:
                env["SPINE_K1_SPLIT_MTP"] = mtp
            c["env_extra"] = env
            cells.append(c)
plan = {"retry_count": src_plan.get("retry_count", 1), "cells": cells}
Path("plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")
print("cells", len(cells))
for i in (0, 3, 6):
    print(cells[i]["cell_id"], cells[i]["env_extra"])
