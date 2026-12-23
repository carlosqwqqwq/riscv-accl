#!/usr/bin/env python3
"""Sweep TCM-related environment switches on K1 decode (llama-bench tg16)."""
import json, os, re, subprocess, time
from pathlib import Path

B = Path.home() / "Projects/riscv-accl-bench-2026-09-27"
LIB = B / "k1-defaults-20261223-r68b/main/build/bin"
VENDOR = Path.home() / "Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
TCM = Path.home() / "Projects/llm-bench/.toolchain/spine-tcm"
OUT = B / "k1-tcm-20261223-r71"
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
MODELS = {
    "2B": B / "k1-mtp-20261222-r61/models/2B-orig-d2t64k.gguf",
    "4B": B / "k1-mtp-20261222-r60/models/4B-orig-d2t64k.gguf",
}
VARIANTS = [
    ("base", {}),
    ("tm1", {"SPINE_K1_TCM_TILE_MULT": "1"}),
    ("tm4", {"SPINE_K1_TCM_TILE_MULT": "4"}),
    ("fbar0", {"SPINE_K1_TCM_FAST_BARRIER": "0"}),
    ("notcm", {"SPINE_K1_NATIVE_TCM": "0"}),
    ("route3", {"SPINE_K1_GEMM_ROUTE": "3"}),
]
rows = []
for model, path in MODELS.items():
    for name, extra in VARIANTS:
        env = {"LD_LIBRARY_PATH": f"{LIB}:{VENDOR}:{TCM}"}
        env.update(extra)
        argv = ["sudo", "-n", "env", "-i"] + [f"{k}={v}" for k, v in env.items()] + [
            "timeout", "180", str(LIB / "llama-bench"),
            "-m", str(path), "-p", "0", "-n", "16", "-r", "2", "-t", "8",
        ]
        t0 = time.time()
        r = subprocess.run(argv, capture_output=True, text=True)
        wall = round(time.time() - t0, 2)
        (RAW / f"{model}-{name}.log").write_text(r.stdout + "\n--- STDERR ---\n" + r.stderr)
        tg = None
        tg_sd = None
        for line in r.stdout.splitlines():
            m = re.search(r"\|\s*tg\d*\s*\|\s*([0-9.]+)\s*(?:±\s*([0-9.]+))?\s*\|", line)
            if m:
                tg = float(m.group(1))
                tg_sd = float(m.group(2)) if m.group(2) else None
        routes = [l for l in (r.stdout + r.stderr).splitlines() if "K1_GEMM_ROUTE" in l]
        rec = {"model": model, "variant": name, "extra": extra, "rc": r.returncode,
               "tg_tok_s": tg, "tg_sd": tg_sd, "wall_s": wall, "route_lines": routes}
        rows.append(rec)
        print(f"{model} {name:7s} rc={r.returncode} tg={tg} ± {tg_sd} wall={wall}s", flush=True)
        (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
(OUT / "done.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
print("DONE", flush=True)

