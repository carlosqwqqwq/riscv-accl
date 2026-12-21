#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -C
mkdir .started
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 10800 8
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
run="$b/k1-history-20261221-r21/main"
test "$(cat "$b/k1-history-20261221-r21-smoke/batch.exit")" = 0
cp "$run/build-receipt.json" .
s="$run/patched-src/ggml"
g="$b/k1-final-20261128-r1/source/ggml"
c="$s/src/ggml-cpu"
vendor="$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
compiler="$HOME/Projects/llm-bench/.toolchain/gcc14/usr/bin/g++-14"
mkdir original candidate
cp "$c/spacemit/rvv_kernels.cpp" original/
patch -F0 --batch -o candidate/rvv_kernels.cpp original/rvv_kernels.cpp < 2026-12-20-k1-attention-stripes.patch
patch -F0 --batch -o timed.cpp stripes.cpp < time.diff
build() {
    "$compiler" -O3 -std=gnu++17 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d -I"$1" -I"$s/include" -I"$g/include" -I"$s/src" -I"$g/src" -I"$c" -I"$c/spacemit" timed.cpp -L"$run/build/bin" -lggml-cpu -lggml-base -pthread -Wl,-rpath-link,"$vendor" -o "$2" > "$2.build.log" 2>&1
}
build original base &
pid=$!
rc=0
build candidate stripes || rc=$?
wait "$pid" || rc=$?
test "$rc" = 0
for name in base stripes; do
    LD_LIBRARY_PATH="$run/build/bin:$vendor:$HOME/Projects/llm-bench/.toolchain/spine-tcm" "./$name" --plan > "$name.plan"
done
python3 -B plan.py
args=(--build-bin "$run/build/bin" --build-receipt "$run/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
"${ctl[@]}" --worker-script "$PWD/worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1
