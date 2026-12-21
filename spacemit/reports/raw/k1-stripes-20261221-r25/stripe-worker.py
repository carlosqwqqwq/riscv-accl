"""Run one history-split attention case under the board controller."""
import argparse
import json
from pathlib import Path
import subprocess

from history_result import parse_result

parser = argparse.ArgumentParser(description=__doc__)
for option in ('cell-json', 'build-bin', 'spert-lib', 'tcm-dir', 'attempt-dir'):
    parser.add_argument('--' + option, type=Path, required=True)
args = parser.parse_args()
folder = args.attempt_dir
folder.mkdir()
cell = json.loads(args.cell_json.read_text())
cmd = [str(Path(cell["binary"]).resolve()), str(cell['heads']), str(cell['queries']), str(cell['prompt_tokens']),
       cell['mask'], str(cell['sink']), cell['kv_type']]
env = {'LD_LIBRARY_PATH': ':'.join(map(str, [args.build_bin, args.spert_lib, args.tcm_dir]))}
if cell['kv_type'] == 'q8_0':
    env['SPINE_K1_FA_Q8_KV'] = '1'
env['SPINE_K1_FA_SPLIT_HISTORY'] = '1' if cell['arm'] == 'split' else '0'
reason = None
metrics = {}
with (folder / 'output.log').open('xb') as out, (folder / 'error.log').open('xb') as err:
    try:
        rc = subprocess.run(cmd, env=env, stdout=out, stderr=err, timeout=cell['deadline_s']).returncode
    except subprocess.TimeoutExpired:
        rc = None
        reason = 'history_timeout'
if rc == 0:
    try:
        result, line, end = (folder / 'output.log').read_text().split('\n')
        tag, value = line.split()
        elapsed = int(value)
        if end or tag != 'elapsed_ns' or elapsed <= 0:
            raise ValueError('invalid_time')
        metrics = parse_result(cell, result + '\n', (folder / 'error.log').read_text())
        metrics['elapsed_ns'] = elapsed
    except ValueError as exc:
        reason = str(exc)
elif rc is not None:
    reason = f'history_exit_{rc}'
result = dict(cell_id=cell['cell_id'], status='failed' if reason else 'passed',
              failure_reason=reason, exit_status=rc, metrics=metrics)
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(1 if reason else 0)
