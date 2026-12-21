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
cp -a "$b/k1-combo-20261221-r22/main/"{build,patched-src,obj,operator.sh} main/
cp "$r/board_worker.py" .
patch --batch -F0 -d main/patched-src -p1 < 2026-12-21-k1-split-head.patch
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
    json.dump(dict(libggml_cpu_sha256=digest('main/build/bin/libggml-cpu.so.0.16.0'),patch_sha256=digest('2026-12-21-k1-split-head.patch')),f,indent=2)
PY
run="$PWD/main"
python3 -B - "$r" <<'PY'
from pathlib import Path
import sys,json
templates = json.loads((Path(sys.argv[1]) / 'plan-short.json').read_text())['cells']
cpu = json.loads(Path('build-receipt.json').read_text())['libggml_cpu_sha256']
on = dict(SPINE_K1_SPLIT_HEAD='1')
cells = []
for model in ('2B', '4B'):
    for arm in ('base', 'head', 'head', 'base', 'chat'):
        kind = 'chat' if arm == 'chat' else 'timing_recall'
        t = next(c for c in templates if c['model'] == model and c['arm'] == 'default' and c['kind'] == kind)
        cells.append(dict(t, cell_id=f'{len(cells) + 1:02}-{model}-{arm}', expected_cpu_sha256=cpu,
                          env_extra={} if arm == 'base' else on, arm='head' if arm == 'chat' else arm,
                          prompt_tokens=0 if kind == 'chat' else 128, n_predict=t['n_predict'] if kind == 'chat' else 32))
with open('plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
PY
args=(--build-bin "$run/build/bin" --build-receipt "$PWD/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
python3 -B - <<'PY'
from pathlib import Path
import json
cells = []
for model, k, extra in [('2B',2048,143032320), ('4B',2560,178790400)]:
    line = f'K={k} N=248320 rows=1 split=1 extra={extra} checked=248320 errors=0\n'
    cells.append(dict(cell_id=model, arm='head', model=model, group=model, kind='operator',
                      threads=8, kv_type='f16', prompt_tokens=0, deadline_s=180, expected=line))
with open('op-plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
PY
s="$run/patched-src/ggml"
vendor="$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
"$HOME/Projects/llm-bench/.toolchain/gcc14/usr/bin/g++-14" -O3 -std=gnu++17 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d -I"$s/include" -I"$s/src" -I"$s/src/ggml-cpu" -I"$b/k1-final-20261128-r1/source/ggml/src" test-head.cpp -o test-head -L"$run/build/bin" -lggml-cpu -lggml-base -Wl,-rpath-link,"$vendor" > op-build.log 2>&1
op=0
"${ctl[@]}" --worker-script "$PWD/operator-worker.py" --batch-dir operator --plan-json op-plan.json > operator.log 2>&1 || op=$?
echo "$op" > operator.exit
"${ctl[@]}" --worker-script "$PWD/worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1

test "$op" = 0
