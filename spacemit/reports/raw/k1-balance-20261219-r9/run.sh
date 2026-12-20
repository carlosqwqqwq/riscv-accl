#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 7200 8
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
args=(--build-bin "$r/build/bin" --build-receipt "$r/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 && exit 2 || test "$?" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
python3 -c 'import time;print(time.time()-time.monotonic())' > clock.start
sudo -n "$probe" --csv --ports --count 6800 --interval 100 > ddr.csv 2> ddr.err &
meter=$!
profile=0
"${ctl[@]}" --worker-script "$PWD/record.py" --batch-dir profile --plan-json profile.json > profile.log 2>&1 || profile=$?
echo "$profile" > profile.exit
python3 -c 'import time;print(time.time()-time.monotonic())' > clock.end
kill -TERM "$meter" || true
wait "$meter" || echo "$?" > ddr.exit
snapshot > end.txt
exit "$profile"

