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
prior="$b/k1-head-20261221-r24"
run="$prior/main"
test "$(cat "$prior/operator.exit")" = 0
cp "$prior"/{board_worker.py,build-receipt.json} .
probe="$b/k1-finals-20261214-r1/hw-probe/ddrbw_probe"
python3 -B - "$prior" <<'PY'
import json, sys
from pathlib import Path
old=json.loads((Path(sys.argv[1])/'plan.json').read_text())['cells']
cells=[]
for model, arms in [('2B',('base','head')), ('4B',('head','base'))]:
    for arm in arms:
        original=next(t for t in old if t['model']==model and t['arm']==arm and t['kind']=='timing_recall')
        cells.append(dict(original,cell_id=f"{len(cells)+1:02}-{model}-{arm}",prompt_tokens=256,n_predict=32))
with open("plan.json","x") as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
with open("windows.json","x") as f:
    json.dump(dict(interval_ms=100,skip_start_ms=350,skip_end_ms=250,port='CPU',bytes_per_count=16),f,indent=2)
PY
args=(--build-bin "$run/build/bin" --build-receipt "$PWD/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
sudo -n "$probe" --interval 100 --count 6 > idle.log 2>&1
python3 -B -c "import time; print(time.time()-time.monotonic())" > clock.start
sudo -n "$probe" --csv --ports --count 12600 --interval 100 > ddr.csv 2> ddr.err &
meter=$!
rc=0
"${ctl[@]}" --worker-script "$PWD/meter-worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1 || rc=$?
echo "$rc" > measure.exit
meter_rc=0
kill -TERM "$meter" || meter_rc=1
wait "$meter" || meter_rc=$?
echo "$meter_rc" > ddr.exit
python3 -B -c "import time; print(time.time()-time.monotonic())" > clock.end
test "$rc" = 0
test "$meter_rc" = 143
test ! -s ddr.err
test -s ddr.csv
