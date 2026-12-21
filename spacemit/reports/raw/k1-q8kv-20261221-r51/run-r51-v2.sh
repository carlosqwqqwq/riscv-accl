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
    snapshot > after-v2.txt || end=$?
    if (( rc == 0 )); then rc=$end; fi
    echo "$rc" > batch-v2.exit
    exit "$rc"
}
trap finish EXIT
snapshot > before-v2.txt
args=(--build-bin "$r50/build/bin" --build-receipt "$PWD/build-receipt.json" \
      --models-dir "$HOME/Projects/spacemit-llama/models" \
      --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" \
      --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")

"${ctl[@]}" --worker-script "$PWD/worker.py" --batch-dir preflight-v2 --plan-json preflight-plan-v2.json > preflight-v2.log 2>&1
log=preflight-v2/attempts/01-2B-trace-q8_0/server.log
grep -q "key=q8_0" "$log"
grep -q "value=q8_0" "$log"
grep -q "SPINE_FA_WIDE_GQA:" "$log"
grep -q "K1_FA path=B1-Q8" "$log"

"${ctl[@]}" --worker-script "$PWD/worker.py" --batch-dir measure-v2 --plan-json plan-v2.json > measure-v2.log 2>&1
