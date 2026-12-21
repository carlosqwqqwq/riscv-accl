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
prior="$b/k1-combo-20261221-r22"
test "$(cat "$prior/batch.exit")" = 0
test "$(cat "$b/k1-stripes-20261221-r25/batch.exit")" = 0
run="$PWD/main"
mkdir main
cp -a "$prior/main/"{build,patched-src,obj} main/
cp "$r"/{board_worker.py,worker.py} .
patch --batch -F0 -d main/patched-src -p1 < 2026-12-20-k1-attention-stripes.patch
cmp main/patched-src/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp "$b/k1-stripes-20261221-r23/candidate/rvv_kernels.cpp"
bash compile.sh > compile.log 2>&1
python3 -B - "$prior" <<'PY'
from pathlib import Path
import json, sys, hashlib
prior = Path(sys.argv[1])
cpu = hashlib.sha256(Path("main/build/bin/libggml-cpu.so.0.16.0").read_bytes()).hexdigest()
control = json.loads((prior / "build-receipt.json").read_text())['libggml_cpu_sha256']
assert cpu != control
with open('build-receipt.json','x') as f:
    json.dump(dict(libggml_cpu_sha256=cpu, combo_cpu_sha256=control),f,indent=2)
templates = json.loads((prior / 'plan.json').read_text())['cells']
cells = []
for model, prompt in [('2B', 512), ('4B', 256)]:
    for arm in ('combo', 'stripes', 'stripes', 'combo', 'chat'):
        kind = 'chat' if arm == 'chat' else 'timing_recall'
        t = next(c for c in templates if c['model']==model and c['arm']=='combo' and c['kind']==kind)
        cells.append(dict(t, cell_id=f'{len(cells)+1:02}-{model}-{arm}', expected_cpu_sha256=control if arm=='combo' else cpu,
                          arm='stripes' if arm=='chat' else arm, prompt_tokens=0 if kind=='chat' else prompt))
with open('plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
PY
args=(--build-bin "$run/build/bin" --build-receipt "$PWD/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
"${ctl[@]}" --worker-script "$PWD/choose.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1
