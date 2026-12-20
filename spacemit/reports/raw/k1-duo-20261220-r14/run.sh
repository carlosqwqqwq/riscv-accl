set -euo pipefail
cd "$(dirname "$0")"
b=$(dirname "$PWD")
r=$b/k1-prefill-20261219-r7/main
export PYTHONDONTWRITEBYTECODE=1
exec 8<>"$b/document-quality-suite.lock"
flock -w 10800 8
test -z "$(ss -H -ltn 'sport = :18599')"
snapshot() {
    date -Ins
    uname -a
    grep -E 'MemTotal|MemAvailable' /proc/meminfo
    grep . /sys/class/drm/card1-HDMI-A-1/dpms /sys/class/thermal/thermal_zone*/temp /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
}
snapshot > before.txt
trap 'rc=$?; echo "$rc" > batch.exit; snapshot > after.txt' EXIT
source_dir="$b/k1-duo-20261220-r13"
test "$(cat "$source_dir/batch.exit")" = 1
test ! -e "$source_dir/plan.json"
test -f "$source_dir/main/test-prefill"
mkdir main
run="$PWD/main"
(
    cd main
    cp -a "$source_dir"/main/{patched-src,build,obj,test-prefill.cpp} .
    sed 's/ timeout 120 / SPINE_K1_SPLIT_DUO=1 timeout 120 /' "$source_dir/main/operator.sh" > operator.sh
    bash operator.sh > operator.log 2> operator.err
    grep -qx 'K=256 N=2048 checked=391168 errors=0' operator.log
    grep -qx 'split-duo active' operator.err
) > operator-build.log 2>&1
cp "$source_dir"/2026-12-20-k1-duo.patch .
PYTHONPATH="$r" python3 -B - "$r" <<'PY'
from board_worker import sha256_file
from pathlib import Path
import sys,json
cpu=sha256_file(Path('main/build/bin/libggml-cpu.so.0.16.0'))
with open('main/build-receipt.json','x') as f:
 json.dump(dict(libggml_cpu_sha256=cpu,patch_sha256=sha256_file(Path('2026-12-20-k1-duo.patch'))),f,indent=2)
templates=json.loads((Path(sys.argv[1])/'plan-short.json').read_text())['cells']
env={'single':{},'duo':{'SPINE_K1_SPLIT_DUO':'1'},'duo4':{'SPINE_K1_SPLIT_DUO':'1','SPINE_K1_SPLIT_PREFILL':'4'}}
cells=[]
for model in ['2B','4B']:
 t=next(c for c in templates if c['model']==model and c['arm']=='default' and c['kind']=='timing_recall')
 for arm in ('single','duo','duo4','duo4','duo','single'):
  cells.append(dict(t,cell_id=f'{len(cells)+1:02}-{model}-{arm}',env_extra=env[arm],arm=arm,expected_cpu_sha256=cpu,prompt_tokens=160,n_predict=12))
with open('plan.json','x') as f:
 json.dump(dict(cells=cells,retry_count=0),f,indent=2)
PY
args=(--build-bin "$run/build/bin" --build-receipt "$run/build-receipt.json" --models-dir "$HOME/Projects/spacemit-llama/models" --spert-lib "$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib" --tcm-dir "$HOME/Projects/llm-bench/.toolchain/spine-tcm")
ctl=(python3 -B "$r/board_controller.py" "${args[@]}")
rc=0
"${ctl[@]}" --batch-dir injection --plan-json "$r/injection/plan.json" --worker-script "$b/k1-finals-20261214-r1/preflight_worker.py" > injection.log 2>&1 || rc=$?
test "$rc" = 1
PYTHONPATH="$r" python3 -B -c "from audit import check_injection,Path; check_injection(Path('injection'))"
"${ctl[@]}" --worker-script "$r/worker.py" --batch-dir measure --plan-json plan.json > measure.log 2>&1

