#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 10800 8
test -z "$(ss -H -ltn 'sport = :18599')"
snapshot() {
    date -Ins
    uname -a
    grep -E 'MemTotal|MemAvailable' /proc/meminfo
    grep . /sys/class/drm/card1-HDMI-A-1/dpms /sys/class/thermal/thermal_zone*/temp /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
}
snapshot > before.txt
trap 'rc=$?; echo "$rc" > batch.exit; snapshot > after.txt' EXIT
run="$r"
s="$r/patched-src/ggml"
g="$b/k1-final-20261128-r1/source/ggml"
c="$s/src/ggml-cpu"
vendor="$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
compiler="$HOME/Projects/llm-bench/.toolchain/gcc14/usr/bin/g++-14"
patch -o instrumented.cpp "$c/spacemit/rvv_kernels.cpp" < probe.patch
"$compiler" -O3 -std=gnu++17 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d \
    -I"$s/include" -I"$g/include" -I"$s/src" -I"$g/src" -I"$c" -I"$c/spacemit" \
    probe.cpp -L"$r/build/bin" -lggml-cpu -lggml-base -pthread -Wl,-rpath-link,"$vendor" -o probe > build.log 2>&1
python3 -B - <<'PY'
import json
cells = []
for heads,model in [(8,'2B'),(16,'4B')]:
    for n in (8192,16384,32768):
        for arm in ('profile','base','packed','split','split','packed','base'):
            cells.append(dict(cell_id=f'{len(cells)+1:02}-{model}-{n}-{arm}',group=model,kind='operator',
                              model=model,heads=heads,prompt_tokens=n,threads=8,kv_type='f16',arm=arm,deadline_s=120))
with open('plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
PY
args=(--build-bin "$run/build/bin" --build-receipt "$run/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
"${ctl[@]}" --worker-script "$PWD/probe-worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1
