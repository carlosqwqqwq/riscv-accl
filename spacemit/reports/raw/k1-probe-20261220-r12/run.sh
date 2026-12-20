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
run=$r
python3 -B - "$r" <<'PY'
from pathlib import Path
import sys,json
templates=json.loads((Path(sys.argv[1])/'plan-short.json').read_text())['cells']
env={'r7':{},'c2':{'SPINE_GDN_PREFILL':'1','SPINE_K1_GDN_REVISION':'1'},'q8':{'SPINE_K1_FA_Q8_KV':'1'}}
cells=[]
for model in ['2B','4B']:
 t=next(c for c in templates if c['model']==model and c['arm']=='default' and c['kind']=='timing_recall')
 for arm in ('r7','c2','q8','q8','c2','r7'):
  cells.append(dict(t,cell_id=f'{len(cells)+1:02}-{model}-{arm}',env_extra=env[arm],arm=arm,kv_type='q8_0' if arm=='q8' else 'f16',n_predict=32))
 for arm in ('r7','c2','q8'):
  t=next(c for c in templates if c['model']==model and c['kind']=='chat')
  cells.append(dict(t,cell_id=f'{len(cells)+1:02}-{model}-chat-{arm}',env_extra=env[arm],arm=arm,kv_type='q8_0' if arm=='q8' else 'f16'))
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

