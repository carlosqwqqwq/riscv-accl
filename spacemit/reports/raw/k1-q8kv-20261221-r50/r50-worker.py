import argparse, json, math, os
from pathlib import Path
import subprocess

PATHS = {'f16': 'B1', 'q8_old': 'B1-Q8', 'q8_new': 'B1-Q8'}

parser = argparse.ArgumentParser()
for opt in ('cell-json', 'build-bin', 'spert-lib', 'tcm-dir', 'attempt-dir'):
    parser.add_argument('--' + opt, type=Path, required=True)
args = parser.parse_args()
folder = args.attempt_dir
folder.mkdir()
cell = json.loads(args.cell_json.read_text())
arm = cell['arm']
kv_type = 'f16' if arm == 'f16' else 'q8_0'
lib_dir = Path(cell['lib_dir'])
env = {'LD_LIBRARY_PATH': ':'.join(map(str, [lib_dir, args.spert_lib, args.tcm_dir]))}
if arm == 'q8_old':
    env['SPINE_K1_FA_Q8_KV'] = '1'
cmd = ['./bench-decode', str(cell['heads']), str(cell['prompt_tokens']), kv_type]
reason = None
timing = {}
with (folder / 'output.log').open('xb') as out, (folder / 'error.log').open('xb') as err:
    try:
        rc = subprocess.run(cmd, env=env, stdout=out, stderr=err, timeout=cell['deadline_s']).returncode
    except subprocess.TimeoutExpired:
        rc = None
        reason = 'probe_timeout'
if rc == 0:
    text = (folder / 'output.log').read_text()
    err_text = (folder / 'error.log').read_text()
    fields = text.split()
    if not text.endswith('\n') or len(fields) != 6:
        reason = 'bad_output'
    else:
        error, ms = float(fields[4]), float(fields[5])
        n, heads, workers, kv = cell['prompt_tokens'], cell['heads'], cell['threads'], cell['kv_heads']
        step = n // workers
        expected = [f'K1_FA path={PATHS[arm]} heads={heads} kv_heads={kv} history={n} chunk={i*step}:{(i+1)*step} worker={i} workers={workers}' for i in range(workers)]
        actual = [line for line in err_text.splitlines() if line.startswith('K1_FA path=')]
        if not (0 <= error <= cell['tolerance'] and 0 < ms < math.inf):
            reason = 'invalid_error_or_time'
        elif sorted(actual) != sorted(expected):
            reason = 'wrong_dispatch'
        else:
            timing = dict(max_error=error, ms=ms, arm=arm, kv_type=kv_type, values=int(fields[3]))
elif rc is not None:
    reason = f'probe_exit_{rc}'
result = dict(cell_id=cell['cell_id'], status='failed' if reason else 'passed',
              failure_reason=reason, exit_status=rc, metrics=timing)
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(1 if reason else 0)
