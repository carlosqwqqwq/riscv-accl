#!/usr/bin/env python3
"""Same-day A/B: current q8_0 kernel vs restored r50 inline q8_0 kernel (legacy lib)."""
import json, statistics, subprocess, time
from pathlib import Path

B = Path.home() / "Projects/riscv-accl-bench-2026-09-27"
RUN = B / "k1-q8kv-20261223-r70"
CUR = B / "k1-defaults-20261223-r68b/main/build/bin"
LEG = RUN / "legacy-lib"
VENDOR = Path.home() / "Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
TCM = Path.home() / "Projects/llm-bench/.toolchain/spine-tcm"
BENCH = B / "k1-q8kv-20261221-r50/bench-decode"
CONFIGS = [("2B", 8, 8192), ("2B", 8, 16384), ("4B", 16, 8192), ("4B", 16, 16384)]
ROUNDS = 12
OUT = RUN / "ab-legacy"
OUT.mkdir(parents=True, exist_ok=True)

def run_one(libdir, heads, hist):
    cmd = ["sudo", "-n", "env", "-i", f"LD_LIBRARY_PATH={libdir}:{CUR}:{VENDOR}:{TCM}",
           "timeout", "180", str(BENCH), str(heads), str(hist), "q8_0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"rc={r.returncode}: {r.stderr[-300:]}")
    f = r.stdout.strip().splitlines()[-1].split()
    return float(f[4]), float(f[5])

raw = OUT / "runs.jsonl"
raw.write_text("")
results = {}
errs = {}
for rnd in range(ROUNDS):
    for model, heads, hist in CONFIGS:
        order = (("cur", CUR), ("legacy", LEG)) if rnd % 2 == 0 else (("legacy", LEG), ("cur", CUR))
        for arm, libdir in order:
            e, ms = run_one(libdir, heads, hist)
            assert e <= 2e-3, f"tol fail {arm} {model} {hist}: {e}"
            key = (arm, model, hist)
            results.setdefault(key, []).append(ms)
            errs.setdefault(key, []).append(e)
            with raw.open("a") as fh:
                fh.write(json.dumps({"round": rnd + 1, "arm": arm, "model": model,
                                     "history": hist, "ms": ms, "max_err": e,
                                     "ts": time.strftime("%H:%M:%S")}) + "\n")
            print(f"r{rnd+1:02d} {arm:6s} {model} {hist:5d} {ms:8.3f} ms err={e:.2e}", flush=True)

summary = []
for model, heads, hist in CONFIGS:
    row = {"model": model, "history": hist, "q8_0": True, "rounds": ROUNDS}
    for arm in ("cur", "legacy"):
        v = sorted(results[(arm, model, hist)])
        n = len(v)
        med = statistics.median(v)
        q1 = v[(n - 1) // 4]
        q3 = v[(3 * (n - 1)) // 4]
        row[arm] = {"runs": results[(arm, model, hist)], "median_ms": med,
                    "mean_ms": statistics.mean(results[(arm, model, hist)]),
                    "min_ms": v[0], "max_ms": v[-1],
                    "iqr_pct_of_median": (q3 - q1) / med * 100.0,
                    "max_err": max(errs[(arm, model, hist)])}
    row["delta_legacy_vs_cur_median_pct"] = (row["legacy"]["median_ms"] - row["cur"]["median_ms"]) / row["cur"]["median_ms"] * 100.0
    summary.append(row)
    print(f"SUMMARY {model} {hist:5d} cur={row['cur']['median_ms']:8.3f} legacy={row['legacy']['median_ms']:8.3f} "
          f"delta={row['delta_legacy_vs_cur_median_pct']:+6.2f}% "
          f"cur_iqr={row['cur']['iqr_pct_of_median']:.2f}% legacy_iqr={row['legacy']['iqr_pct_of_median']:.2f}%", flush=True)

(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(OUT / "done.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
print("DONE", flush=True)

