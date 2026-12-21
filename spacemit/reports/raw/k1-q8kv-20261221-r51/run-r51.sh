#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
b=$(dirname "$PWD")
r="$b/k1-prefill-20261219-r7/main"
r50="$b/k1-q8kv-20261221-r50/main"
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 10800 8
snapshot() {
    date -Ins && uname -a && grep -E 'MemTotal|MemAvailable' /proc/meminfo &&
    grep . /sys/class/drm/card1-HDMI-A-1/dpms /sys/class/thermal/thermal_zone*/temp /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
}
finish() {
    local rc=$? end=0
    snapshot > after.txt || end=$?
    if (( rc == 0 )); then rc=$end; fi
    echo "$rc" > batch.exit
    exit "$rc"
}
trap finish EXIT
snapshot > before.txt
args=(--build-bin "$r50/build/bin" --build-receipt "$PWD/build-receipt.json" \
      --models-dir "$HOME/Projects/spacemit-llama/models" \
      --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" \
      --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")

# 1. Fault injection batch.
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" \
    --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection, Path; check_injection(Path('injection'))"

# 2. Trace preflight confirming default-on prefill + decode Q8_0 paths in llama-server.
"${ctl[@]}" --worker-script "$PWD/worker.py" --batch-dir preflight --plan-json preflight-plan.json > preflight.log 2>&1
log=preflight/attempts/01-2B-trace-q8_0/server.log
grep -q "key=q8_0" "$log"
grep -q "value=q8_0" "$log"
grep -q "SPINE_FA_WIDE_GQA:" "$log"
grep -q "K1_FA path=B1-Q8" "$log"

# 3. Main r51 paired benchmark.
"${ctl[@]}" --worker-script "$PWD/worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1
