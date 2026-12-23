#!/usr/bin/env python3
import copy, json
from pathlib import Path

B = Path.home() / "Projects/riscv-accl-bench-2026-09-27"
R67 = B / "k1-defaults-20261223-r67"
R68 = B / "k1-defaults-20261223-r68"
sha = json.loads((R68 / "build-receipt.json").read_text())["libggml_cpu_sha256"]
src = json.loads((R67 / "plan.json").read_text())
by_id = {c["cell_id"]: c for c in src["cells"]}
bases = {
    "4B-zh": by_id["01-4B-zh-default-r1"],
    "4B-py": by_id["13-4B-py-default-r1"],
    "2B-zh": by_id["25-2B-zh-default-r1"],
}
cells = []
port = 8911
n = 0
for tag, base in bases.items():
    for r in (1, 2, 3):
        n += 1
        c = copy.deepcopy(base)
        c["cell_id"] = f"{n:02d}-{tag}-newdefault-r{r}"
        c["group"] = f"D-{tag}-newdefault"
        c["port"] = port; port += 1
        c["expected_cpu_sha256"] = sha
        cells.append(c)
    n += 1
    c = copy.deepcopy(base)
    c["cell_id"] = f"{n:02d}-{tag}-oldoverride-r1"
    c["group"] = f"D-{tag}-oldoverride"
    c["port"] = port; port += 1
    c["expected_cpu_sha256"] = sha
    env = dict(c.get("env_extra") or {})
    env["SPINE_K1_SPLIT_VERIFY"] = "6"
    env["SPINE_K1_SPLIT_MTP"] = "0"
    c["env_extra"] = env
    cells.append(c)
plan = {"retry_count": 1, "cells": cells}
(R68 / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")
print("cells", len(cells), "sha", sha)
for c in cells[:2] + cells[3:4]:
    print(c["cell_id"], c["env_extra"], c["expected_cpu_sha256"][:12])
