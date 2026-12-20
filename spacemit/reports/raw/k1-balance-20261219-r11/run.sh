#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 10800 8
test -z "$(ss -H -ltn 'sport = :18599')"
test ! -e injection
dpms=/sys/class/drm/card1-HDMI-A-1/dpms
blank=/sys/class/graphics/fb0/blank
probe=$b/k1-finals-20261214-r1/hw-probe/ddrbw_probe
snapshot() {
    date -Ins
    uname -a
    grep -E 'MemTotal|MemAvailable' /proc/meminfo
    grep . "$dpms" /sys/class/thermal/thermal_zone*/temp /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
}
snapshot > initial.txt
display=$(cat "$dpms")
finish() {
    rc=$?
    if [[ "$display" == On && $(cat "$dpms") == Off ]]; then
        echo 0 | sudo -n tee "$blank" >/dev/null
    fi
    snapshot > after.txt
    echo "$rc" > batch.exit
}
trap finish EXIT
if [[ "$display" == On ]]; then
    ! systemctl is-active --quiet display-manager || exit 2
    ! pgrep -x labwc || exit 2
    echo 4 | sudo -n tee "$blank" >/dev/null
    sleep 1
fi
test "$(cat "$dpms")" = Off
snapshot > before.txt
sudo -n "$probe" --interval 100 --count 6 > idle.log 2>&1
mkdir main
(
    cd main
    cp -a "$r"/{patched-src,build,obj,operator.sh,test-prefill.cpp} .
    patch -p1 -d patched-src < ../trim.patch
    sed "s|$r/|$PWD/|g" "$r/compile.sh" > compile.sh
    bash compile.sh
    patch -p1 < ../one-row.patch
    sed -i 's/timeout 120/SPINE_K1_TRIM_DECODE=1 timeout 120/' operator.sh
    bash operator.sh > operator.log 2> operator.err
    diff -u ../expected.txt operator.log
    grep -qx 'decode-width blk.0.ffn_up.weight 2816' operator.err
    grep -qx 'decode-width blk.0.ffn_up.weight 4352' operator.err
) > compile.log 2>&1
PYTHONPATH="$r" python3 -B - <<'PY'
from board_worker import sha256_file
from pathlib import Path
import json
cpu=sha256_file(Path('main/build/bin/libggml-cpu.so.0.16.0'))
receipt=dict(libggml_cpu_sha256=cpu, patch_sha256=sha256_file(Path('trim.patch')))
plan=json.loads(Path('template.json').read_text())
for c in plan['cells']:
    c["expected_cpu_sha256"]=cpu
for key,obj in [('build-receipt',receipt),('decode',plan)]:
    with open(key+'.json','x') as f:
        json.dump(obj,f,indent=2)
PY
args=(--build-bin "$PWD/main/build/bin" --build-receipt "$PWD/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 && exit 2 || test "$?" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
rc=0
"${ctl[@]}" --worker-script "$r/worker.py" --batch-dir decode --plan-json decode.json > decode.log 2>&1 || rc=$?
echo "$rc" > decode.exit
snapshot > end.txt
exit "$rc"

