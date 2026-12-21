#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -C
mkdir .started
for i in {1..360}; do
    if test -f build.exit; then break; fi
    sleep 2
done
test "$(cat build.exit)" = 0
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
run="$PWD/main"
python3 -B - "$r" <<'PY'
from pathlib import Path
import sys,json
templates = json.loads((Path(sys.argv[1]) / 'plan-short.json').read_text())['cells']
cpu = json.loads(Path('build-receipt.json').read_text())['libggml_cpu_sha256']
off = dict(SPINE_GDN_PREFILL='0', SPINE_K1_GDN_REVISION='0', SPINE_K1_SPLIT_DUO='0')
cells = []
for model in ('2B', '4B'):
    for arm in ('single', 'combo', 'combo', 'single', 'chat'):
        kind = 'chat' if arm == 'chat' else 'timing_recall'
        t = next(c for c in templates if c['model'] == model and c['arm'] == 'default' and c['kind'] == kind)
        cells.append(dict(t, cell_id=f'{len(cells) + 1:02}-{model}-{arm}', expected_cpu_sha256=cpu,
                          env_extra=off if arm == 'single' else {}, arm='combo' if arm == 'chat' else arm,
                          prompt_tokens=0 if kind == 'chat' else 512, n_predict=t['n_predict'] if kind == 'chat' else 16))
with open('plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
PY
args=(--build-bin "$run/build/bin" --build-receipt "$PWD/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
"${ctl[@]}" --worker-script "$r/worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1

