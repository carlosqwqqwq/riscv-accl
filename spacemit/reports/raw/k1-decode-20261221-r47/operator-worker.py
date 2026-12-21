"""Check one full output projection on K1."""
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
libs = ':'.join(map(str, [args.build_bin, args.spert_lib, args.tcm_dir]))
cmd = ['sudo', '-n', 'env', '-i', 'LD_LIBRARY_PATH=' + libs, 'SPINE_K1_SPLIT_HEAD=1',
       'timeout', str(cell['deadline_s']), './test-head', cell['model'], cell['layout'], str(cell['rows'])]
with (folder / 'output.log').open('xb') as out, (folder / 'error.log').open('xb') as err:
    rc = subprocess.run(cmd, stdout=out, stderr=err).returncode
output = (folder / 'output.log').read_text()
trace = (folder / 'error.log').read_text().splitlines()
reason = None
if rc:
    reason = f'operator_exit_{rc}'
elif output != cell['expected'] or trace.count('split-head token_embd.weight 124160') != int(cell['layout']=='compact') or trace.count('split-pack token_embd.weight 0') != 1:
    reason = 'unexpected_projection'
result = dict(cell_id=cell['cell_id'], status='failed' if reason else 'passed',
              failure_reason=reason, exit_status=rc, metrics={'output':output.strip()})
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(1 if reason else 0)
