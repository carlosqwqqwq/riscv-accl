"""Run one attention probe under the board controller."""
import argparse
import json
from pathlib import Path
import subprocess

from probe_result import parse_result

parser = argparse.ArgumentParser(description=__doc__)
for option in ('cell-json', 'build-bin', 'spert-lib', 'tcm-dir', 'attempt-dir'):
    parser.add_argument('--' + option, type=Path, required=True)
args = parser.parse_args()
folder = args.attempt_dir
folder.mkdir()
cell = json.loads(args.cell_json.read_text())
cmd = ['./probe', str(cell['heads']), str(cell['prompt_tokens']), cell['arm']]
env = {'LD_LIBRARY_PATH': ':'.join(map(str, [args.build_bin, args.spert_lib, args.tcm_dir]))}
reason = None
timing = {}
with (folder / 'output.log').open('xb') as out, (folder / 'error.log').open('xb') as err:
    try:
        rc = subprocess.run(cmd, env=env, stdout=out, stderr=err, timeout=cell['deadline_s']).returncode
    except subprocess.TimeoutExpired:
        rc = None
        reason = 'probe_timeout'
if rc == 0:
    try:
        timing = parse_result(cell, (folder / 'output.log').read_text(), (folder / 'error.log').read_text())
    except ValueError as exc:
        reason = str(exc)
elif rc is not None:
    reason = f'probe_exit_{rc}'
result = dict(cell_id=cell['cell_id'], status='failed' if reason else 'passed',
              failure_reason=reason, exit_status=rc, metrics=timing)
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(1 if reason else 0)
