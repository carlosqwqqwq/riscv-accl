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
prior="$b/k1-reads-20261221-r35"
control="$b/k1-reads-20261221-r35"
test "$(cat "$control/batch.exit")" = 0
cp "$r/board_worker.py" .
mkdir main
cp -a "$prior/main/"{build,patched-src,obj,operator.sh,test-prefill.cpp} main/
patch --batch --forward --no-backup-if-mismatch -F0 -d main/patched-src -p1 < 2026-12-21-k1-compact-head.patch
patch --batch --forward --no-backup-if-mismatch -F0 -d main/patched-src -p1 < 2026-12-21-k1-compact-layers.patch
bash compile.sh > compile.log 2>&1
python3 -B - <<'PY'
from pathlib import Path
import json,hashlib
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
with open('build-receipt.json','x') as f:
    json.dump(dict(libggml_cpu_sha256=digest('main/build/bin/libggml-cpu.so.0.16.0')),f,indent=2)
PY
run="$PWD/main"
(cd main && bash operator.sh) > operator.log 2> operator.err
grep -Fx 'K=256 N=2048 checked=391168 errors=0' operator.log
grep -Fx 'split-four active' operator.err
probe="$b/k1-finals-20261214-r1/hw-probe/ddrbw_probe"
python3 -B - <<'PY'
from pathlib import Path
import json
plan=json.loads(Path('config.json').read_text())
cpu = json.loads(Path('build-receipt.json').read_text())['libggml_cpu_sha256']
control = json.loads((Path.cwd().parent/"k1-reads-20261221-r35"/"build-receipt.json").read_text())["libggml_cpu_sha256"]
for c in plan["cells"]:
    c['expected_cpu_sha256'] = control if c['arm']=='base' else cpu
with open('plan.json','x') as f:
    json.dump(plan,f,indent=2)
PY
args=(--build-bin "$run/build/bin" --build-receipt "$PWD/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
s="$run/patched-src/ggml"
vendor="$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
"$HOME/Projects/llm-bench/.toolchain/gcc14/usr/bin/g++-14" -O3 -std=gnu++17 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d -I"$s/include" -I"$s/src" -I"$s/src/ggml-cpu" -I"$b/k1-final-20261128-r1/source/ggml/src" test-head.cpp -o test-head -L"$run/build/bin" -lggml-cpu -lggml-base -Wl,-rpath-link,"$vendor" > op-build.log 2>&1
op=0
"${ctl[@]}" --worker-script "$PWD/operator-worker.py" --batch-dir operator --plan-json op-plan.json > head-operator.log 2>&1 || op=$?
echo "$op" > operator.exit
sudo -n "$probe" --interval 100 --count 6 > idle.log 2>&1
python3 -B -c "import time; print(time.time()-time.monotonic())" > clock.start
sudo -n "$probe" --csv --ports --count 12600 --interval 100 > ddr.csv 2> ddr.err &
meter=$!
rc=0
"${ctl[@]}" --worker-script "$PWD/choose.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1 || rc=$?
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
test "$op" = 0
