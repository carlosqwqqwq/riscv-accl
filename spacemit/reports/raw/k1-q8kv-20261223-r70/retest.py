#!/usr/bin/env python3
"""Re-measure q8_0 KV attention operator with high repetition (interleaved)."""
import json, statistics, subprocess, time
from pathlib import Path

B = Path.home() / "Projects/riscv-accl-bench-2026-09-27"
LIB = B / "k1-defaults-20261223-r68b/main/build/bin"
VENDOR = Path.home() / "Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
TCM = Path.home() / "Projects/llm-bench/.toolchain/spine-tcm"
BENCH = B / "k1-q8kv-20261221-r50/bench-decode"
OUT = Path(__file__).resolve().parent
Q8_REPS = 16
F16_REPS = 4

BASELINE_R50 = {
    ("f16", "2B", 8192): 6.428, ("f16", "2B", 16384): 12.591, ("f16", "2B", 32768): 24.683,
    ("f16", "4B", 8192): 20.890, ("f16", "4B", 16384): 41.582, ("f16", "4B", 32768): 78.661,
    ("q8_0", "2B", 8192): 3.166, ("q8_0", "2B", 16384): 6.477, ("q8_0", "2B", 32768): 13.607,
    ("q8_0", "4B", 8192): 7.201, ("q8_0", "4B", 16384): 12.316, ("q8_0", "4B", 32768): 24.213,
}

def run_one(heads, hist, kv):
    cmd = ["sudo", "-n", "env", "-i", f"LD_LIBRARY_PATH={LIB}:{VENDOR}:{TCM}",
           "timeout", "180", str(BENCH), str(heads), str(hist), kv]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{kv} {heads} {hist} rc={r.returncode}: {r.stderr[-300:]}")
    f = r.stdout.strip().splitlines()[-1].split()
    return float(f[4]), float(f[5]), wall

configs = []
for kv in ("q8_0", "f16"):
    for model, heads in (("2B", 8), ("4B", 16)):
        for hist in (8192, 16384, 32768):
            configs.append((kv, model, heads, hist))

raw = OUT / "runs.jsonl"
raw.write_text("")
results = {cfg: [] for cfg in configs}
errors = {cfg: [] for cfg in configs}

for rnd in range(Q8_REPS):
    q8 = [c for c in configs if c[0] == "q8_0"]
    n = len(q8)
    order = [q8[(i + rnd) % n] for i in range(n)]
    if rnd < F16_REPS:
        f16 = [c for c in configs if c[0] == "f16"]
        m = len(f16)
        order += [f16[(i + rnd) % m] for i in range(m)]
    for cfg in order:
        kv, model, heads, hist = cfg
        e, ms, wall = run_one(heads, hist, kv)
        results[cfg].append(ms)
        errors[cfg].append(e)
        rec = {"round": rnd + 1, "kv": kv, "model": model, "heads": heads,
               "history": hist, "ms": ms, "max_err": e, "wall_s": round(wall, 3),
               "ts": time.strftime("%H:%M:%S")}
        with raw.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        tol = 1e-4 if kv == "f16" else 2e-3
        assert e <= tol, f"tolerance fail {cfg}: {e}"
        print(f"r{rnd+1:02d} {kv:4s} {model} {hist:5d} {ms:8.3f} ms err={e:.2e}", flush=True)

summary = []
for cfg in configs:
    kv, model, heads, hist = cfg
    vals = sorted(results[cfg])
    n = len(vals)
    med = statistics.median(vals)
    q1 = vals[(n - 1) // 4]
    q3 = vals[(3 * (n - 1)) // 4]
    r50 = BASELINE_R50[(kv, model, hist)]
    row = {
        "kv": kv, "model": model, "heads": heads, "history": hist,
        "runs": results[cfg], "n": n, "median_ms": med,
        "mean_ms": statistics.mean(results[cfg]),
        "stdev_ms": statistics.stdev(results[cfg]) if n > 1 else 0.0,
        "min_ms": vals[0], "max_ms": vals[-1],
        "q1_ms": q1, "q3_ms": q3, "iqr_pct_of_median": (q3 - q1) / med * 100.0,
        "max_err": max(errors[cfg]),
        "r50_recorded_ms": r50, "delta_median_vs_r50_pct": (med - r50) / r50 * 100.0,
    }
    summary.append(row)
    print(f"SUMMARY {kv:4s} {model} {hist:5d} n={n} median={med:8.3f} "
          f"mean={row['mean_ms']:8.3f} iqr={row['iqr_pct_of_median']:5.2f}% "
          f"min={vals[0]:7.3f} max={vals[-1]:7.3f} r50={r50:7.3f} "
          f"delta={row['delta_median_vs_r50_pct']:+6.2f}%", flush=True)

(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(OUT / "done.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
print("DONE", flush=True)

