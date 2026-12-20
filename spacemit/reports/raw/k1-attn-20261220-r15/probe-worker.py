"""Run one attention probe under the board controller."""
import argparse
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
for option in ('cell-json', 'build-bin', 'spert-lib', 'tcm-dir', 'attempt-dir'):
    parser.add_argument('--' + option, type=Path, required=True)
args = parser.parse_args()
folder = args.attempt_dir
folder.mkdir()
cell = json.loads(args.cell_json.read_text())
cmd = ['./probe', str(cell['heads']), str(cell['prompt_tokens']), cell['arm']]
env = {'LD_LIBRARY_PATH': ':'.join(map(str, [args.build_bin, args.spert_lib, args.tcm_dir]))}
with (folder / 'output.log').open('xb') as out, (folder / 'error.log').open('xb') as err:
    rc = subprocess.run(cmd, env=env, stdout=out, stderr=err, timeout=cell['deadline_s']).returncode
result = dict(cell_id=cell['cell_id'], status='failed' if rc else 'passed',
              failure_reason=f'probe_exit_{rc}' if rc else None, exit_status=rc)
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(1 if rc else 0)
