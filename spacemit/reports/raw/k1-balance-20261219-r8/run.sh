#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 300 8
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
main=("${ctl[@]}" --worker-script "$r/worker.py")
python3 -c 'import time;print(time.time()-time.monotonic())' > clock.start
sudo -n "$probe" --csv --ports --count 6800 --interval 100 > ddr.csv 2> ddr.err &
meter=$!
profile=0
sudo -n perf record -N --clockid mono -T --sample-cpu -F 199 -e cpu-clock:u -o "$PWD/perf.data" -- runuser -u "$USER" -- "${main[@]}" --batch-dir profile --plan-json profile.json > profile.log 2>&1 || profile=$?
echo "$profile" > profile.exit
python3 -c 'import time;print(time.time()-time.monotonic())' > clock.end
kill -TERM "$meter" || true
wait "$meter" || echo "$?" > ddr.exit
extract=0
sudo -n perf script -i perf.data --show-lost-events -F comm,pid,cpu,time,sym,symoff,dso > samples.txt 2> samples.err || extract=$?
echo "$extract" > samples.exit
snapshot > scan-start.txt
scan=0
"${main[@]}" --batch-dir scan --plan-json scan.json > scan.log 2>&1 || scan=$?
echo "$scan" > scan.exit
test "$scan" = 0 && test "$extract" = 0 && test "$profile" = 0

