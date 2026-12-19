#!/usr/bin/env bash
set -u
b="$HOME/Projects/riscv-accl-bench-2026-09-27/k1-profile-20261219-r2"
w="$b/profile"
mkdir -p "$w"
cd "$w" || exit 1
exec 8<>"$HOME/Projects/riscv-accl-bench-2026-09-27/document-quality-suite.lock"
flock -w 1000 8 || exit 1
if [ -n "$(ss -H -ltn 'sport = :18599')" ]; then echo "port busy" >&2; exit 1; fi
rm -rf "$w/measure" "$w/perf.data" "$w/ddr.csv" "$w/samples.txt" "$w/symbols.txt" "$w/stamps.txt"
date -Ins > start
python3 -c 'import time;print(time.time()-time.monotonic())' > clock.start
sudo -n "$HOME/Projects/riscv-accl-bench-2026-09-27/k1-finals-20261214-r1/hw-probe/ddrbw_probe" --csv --ports --count 3600 --interval 100 > ddr.csv 2>ddr.err &
meter=$!
sudo -n perf record -N --clockid mono -T --sample-cpu -F 199 -e cpu-clock:u -o "$w/perf.data" -- python3 -B "$HOME/Projects/riscv-accl-bench-2026-09-27/k1-split-20261219-r2/main/board_controller.py" --batch-dir "$w/measure" --plan-json "$b/plan.json" --worker-script "$HOME/Projects/riscv-accl-bench-2026-09-27/k1-split-20261219-r2/main/board_worker.py" --build-bin "$HOME/Projects/riscv-accl-bench-2026-09-27/k1-split-20261219-r2/main/build/bin" --build-receipt "$HOME/Projects/riscv-accl-bench-2026-09-27/k1-split-20261219-r2/main/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm" > measure.log 2> measure.err
rc=$?
echo "$rc" > measure.exit
python3 -c 'import time;print(time.time()-time.monotonic())' > clock.end
kill "$meter" 2>/dev/null; wait "$meter" 2>/dev/null
echo $? > ddr.exit
date -Ins > end
if [ -f perf.data ]; then
  sudo -n perf script -i perf.data --show-lost-events -F comm,pid,cpu,time,sym,symoff,dso > samples.txt 2> samples.err
  sc=$?; echo "$sc" > samples.exit
else
  sc=1
fi
stat -c '%y %n' measure/attempts/*/server.log measure/attempts/*/attempt_result.json > stamps.txt 2>/dev/null
if [ "$rc" -ne 0 ] || [ "$sc" -ne 0 ]; then exit 1; fi
exit 0
