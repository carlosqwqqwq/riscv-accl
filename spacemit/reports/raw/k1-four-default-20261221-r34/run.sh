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
test "$(cat "$b/k1-combo-20261221-r22/build.exit")" = 0
mkdir main
cp -a "$b/k1-combo-20261221-r22/main/"{build,patched-src,obj,operator.sh,test-prefill.cpp} main/
cp "$r/board_worker.py" .
patch --batch -F0 -d main/patched-src -p1 < 2026-12-21-k1-four-rows.patch
patch --batch -F0 -d main/patched-src -p1 < 2026-12-21-k1-four-default.patch
python3 -B - <<'PY'
from pathlib import Path
root=Path.cwd()
old=root.parent/'k1-finals-merged-20261218-r1'
cpu=(old/'compile-cpu.sh').read_text().splitlines()
cmd=[*cpu[:3],cpu[6],cpu[8]]
script='\n'.join(cmd).replace(str(old),str(root/'main'))+'\n'
for line in script.splitlines()[3:]:
    assert ' -o '+str(root/'main/')+'/' in line
with open('compile.sh','x') as f:
    f.write(script)
PY
bash compile.sh > compile.log 2>&1
python3 -B - <<'PY'
from pathlib import Path
import json,hashlib
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
with open('build-receipt.json','x') as f:
    json.dump(dict(libggml_cpu_sha256=digest('main/build/bin/libggml-cpu.so.0.16.0'),patch_sha256=digest('2026-12-21-k1-four-rows.patch'),default_sha256=digest('2026-12-21-k1-four-default.patch')),f,indent=2)
PY
run="$PWD/main"
(cd main && bash operator.sh) > operator.log 2> operator.err
grep -Fx 'K=256 N=2048 checked=391168 errors=0' operator.log
grep -Fx 'split-four active' operator.err
probe="$b/k1-finals-20261214-r1/hw-probe/ddrbw_probe"
python3 -B - "$r" <<'PY'
from pathlib import Path
import sys,json
templates = json.loads((Path(sys.argv[1]) / 'plan-short.json').read_text())['cells']
cpu = json.loads(Path('build-receipt.json').read_text())['libggml_cpu_sha256']
off = dict(SPINE_K1_SPLIT_FOUR='0')
cells = []
for model in ('2B', '4B'):
    for arm in ('base', 'four', 'four', 'base'):
        kind = 'timing_recall'
        t = next(c for c in templates if c['model'] == model and c['arm'] == 'default' and c['kind'] == kind)
        cells.append(dict(t, cell_id=f'{len(cells) + 1:02}-{model}-{arm}', expected_cpu_sha256=cpu,
                          env_extra=off if arm == 'base' else {}, arm=arm,
                          prompt_tokens=512, n_predict=16))
with open('plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
chats = []
for model in ('2B','4B'):
    t = next(c for c in templates if c['model']==model and c['arm']=='default' and c['kind']=='chat')
    chats.append(dict(t,cell_id=model+'-chat',arm='four',env_extra={},expected_cpu_sha256=cpu))
with open('chats.json','x') as f:
    json.dump(dict(cells=chats,retry_count=0),f,indent=2)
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
chat_rc=0
"${ctl[@]}" --worker-script "$PWD/meter-worker.py" --batch-dir dialog --plan-json chats.json > dialog.log 2>&1 || chat_rc=$?
echo "$chat_rc" > dialog.exit
test "$rc" = 0
test "$chat_rc" = 0
test "$meter_rc" = 143
test ! -s ddr.err
test -s ddr.csv
