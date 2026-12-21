#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -C
mkdir .started
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -n 8
snapshot() {
    date -Ins &&
    uname -a &&
    grep -E 'MemTotal|MemAvailable' /proc/meminfo &&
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
listeners=$(ss -H -ltn 'sport = :18599')
test -z "$listeners"
run="$r"
cp "$r/build-receipt.json" .
cxx="$HOME/Projects/llm-bench/.toolchain/gcc14/usr/bin/g++-14"
"$cxx" -std=gnu++17 -O3 -DNDEBUG -march=rv64gcv_zfh_zvfh_zicbop_zihintpause_zba -mabi=lp64d -pthread -fPIC scan.cpp -o scan > compile.log 2>&1
objdump -dC scan > asm.log
args=(--build-bin "$run/build/bin" --build-receipt "$PWD/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
"${ctl[@]}" --worker-script "$PWD/scan-worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1
