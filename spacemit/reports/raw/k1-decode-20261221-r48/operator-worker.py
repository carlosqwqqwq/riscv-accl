"""Check one projection on K1."""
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
cmd = ['sudo', '-n', 'env', '-i', 'LD_LIBRARY_PATH=' + libs, *[f'{k}={v}' for k,v in cell['env'].items()],
       'timeout', str(cell['deadline_s']), './test-head', *cell['args']]
with (folder / 'output.log').open('xb') as out, (folder / 'error.log').open('xb') as err:
    rc = subprocess.run(cmd, stdout=out, stderr=err).returncode
output = (folder / 'output.log').read_text()
trace = (folder / 'error.log').read_text().splitlines()
reason = None
if rc:
    reason = f'operator_exit_{rc}'
elif (output != cell['expect'] or any(trace.count(k.strip())!=1 for k in cell['must'])
      or any(line.startswith(k) for k in cell['forbid'] for line in trace)):
    reason = 'unexpected_projection'
result = dict(cell_id=cell['cell_id'], status='failed' if reason else 'passed',
              failure_reason=reason, exit_status=rc, metrics={'output':output.strip()})
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(1 if reason else 0)
