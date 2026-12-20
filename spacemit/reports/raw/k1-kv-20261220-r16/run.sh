#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -C
mkdir .started
case "${1:-prefill}" in
    prefill) src=probe.cpp ;;
    decode) src=decode.cpp ;;
    *) echo "Use run.sh prefill or run.sh decode." >&2; exit 2 ;;
esac
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 10800 8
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
if [[ $src == probe.cpp ]]; then
    patch -F0 -o instrumented.cpp "$c/spacemit/rvv_kernels.cpp" < probe.patch
fi
"$compiler" -O3 -std=gnu++17 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d \
    -I"$s/include" -I"$g/include" -I"$s/src" -I"$g/src" -I"$c" -I"$c/spacemit" \
    "$src" -L"$r/build/bin" -lggml-cpu -lggml-base -pthread -Wl,-rpath-link,"$vendor" -o probe > build.log 2>&1
LD_LIBRARY_PATH="$run/build/bin:$vendor:$HOME/Projects/llm-bench/.toolchain/spine-tcm" ./probe --plan > shapes.txt
python3 -B - <<'PY'
import json
from pathlib import Path
from probe_result import PATHS

cells = []
for line in Path('shapes.txt').read_text().splitlines():
    heads, n, arm, threads, kv, values, tolerance = line.split()
    model = f'{kv}B'
    cells.append(dict(cell_id=f'{len(cells)+1:02}-{model}-{n}-{arm}', group=model, kind='operator',
                      model=model, heads=int(heads), prompt_tokens=int(n), threads=int(threads),
                      kv_type=arm if arm in PATHS else 'f16', arm=arm, deadline_s=120,
                      kv_heads=int(kv), values=int(values), tolerance=float(tolerance)))
if not cells:
    raise SystemExit('Empty probe plan.')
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
