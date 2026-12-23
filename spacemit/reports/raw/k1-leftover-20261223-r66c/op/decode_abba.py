#!/usr/bin/env python3
"""Measure r65-final decode attention operator timing and compare with recorded r50/r53 values."""
import json
import statistics
import subprocess
from pathlib import Path

B = Path.home() / "Projects/riscv-accl-bench-2026-09-27"
LIB = B / "k1-leftover-20261223-r66c/main/build/bin"
VENDOR = Path.home() / "Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
TCM = Path.home() / "Projects/llm-bench/.toolchain/spine-tcm"
BENCH = B / "k1-q8kv-20261221-r50/bench-decode"

# Recorded in spacemit/experiments/2026-12-22-k1-sprint.md section 2 (decode-summary.json, ABBA means).
BASELINE = {
    ("f16", "2B", 8192): (6.428, 5.142),
    ("f16", "2B", 16384): (12.591, 9.724),
    ("f16", "2B", 32768): (24.683, 17.963),
    ("f16", "4B", 8192): (20.890, 10.777),
    ("f16", "4B", 16384): (41.582, 21.248),
    ("f16", "4B", 32768): (78.661, 42.642),
    ("q8_0", "2B", 8192): (3.166, 3.361),
    ("q8_0", "2B", 16384): (6.477, 7.426),
    ("q8_0", "2B", 32768): (13.607, 12.498),
    ("q8_0", "4B", 8192): (7.201, 7.122),
    ("q8_0", "4B", 16384): (12.316, 12.301),
    ("q8_0", "4B", 32768): (24.213, 24.088),
}


def run_one(heads, hist, kv):
    cmd = ["sudo", "-n", "env", "-i", f"LD_LIBRARY_PATH={LIB}:{VENDOR}:{TCM}",
           "timeout", "120", str(BENCH), str(heads), str(hist), kv]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    fields = r.stdout.strip().splitlines()[-1].split()
    return float(fields[4]), float(fields[5])


rows = []
fails = []
for kv in ("f16", "q8_0"):
    for model, heads in (("2B", 8), ("4B", 16)):
        for hist in (8192, 16384):
            vals = []
            errs = []
            for _ in range(4):
                e, ms = run_one(heads, hist, kv)
                vals.append(ms)
                errs.append(e)
            mean = statistics.mean(vals)
            max_err = max(errs)
            tol = 1e-4 if kv == "f16" else 2e-3
            ok = max_err <= tol
            r50, r53 = BASELINE[(kv, model, hist)]
            d50 = (mean - r50) / r50 * 100.0
            d53 = (mean - r53) / r53 * 100.0
            if not ok:
                fails.append(f"{kv} {model} {hist}: err={max_err}")
            row = {"kv": kv, "model": model, "heads": heads, "history": hist,
                   "r65_ms": mean, "r65_runs": vals, "r65_max_err": max_err,
                   "r50_recorded_ms": r50, "r53_recorded_ms": r53,
                   "delta_vs_r50_pct": d50, "delta_vs_r53_pct": d53, "ok": ok}
            rows.append(row)
            print(f"{kv:5s} {model} hist={hist:5d} r65={mean:8.3f} ms "
                  f"r50={r50:8.3f} ({d50:+7.2f}%) r53={r53:8.3f} ({d53:+7.2f}%) "
                  f"err={max_err:.3e} ok={ok}")

Path("decode-summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
if fails:
    print("DECODE_ABBA_FAIL: " + "; ".join(fails))
    raise SystemExit(1)
print("DECODE_ABBA_OK")
