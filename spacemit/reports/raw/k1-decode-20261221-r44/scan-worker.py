"""Check one memory probe and record the time of each result."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
for option in ('cell-json', 'build-bin', 'spert-lib', 'tcm-dir', 'attempt-dir'):
    parser.add_argument('--' + option, type=Path, required=True)
args = parser.parse_args()
folder = args.attempt_dir
folder.mkdir()
cell = json.loads(args.cell_json.read_text())
cmd = ['timeout', str(cell['deadline_s']), './scan',cell['arm']]
with (folder/'output.log').open('xb') as out, (folder/'error.log').open('xb') as err:
    rc=subprocess.run(cmd,stdout=out,stderr=err).returncode
metrics={}
reason=None
if rc:
    reason=f'scan_exit_{rc}'
else:
    metrics=json.loads((folder/'output.log').read_text())
    if metrics['errors'] or metrics['arm']!=cell['arm'] or metrics['checked']!=cell['outputs'] or len(metrics['ns'])!=cell['rounds'] or min(metrics['ns'])<=0:
        reason='bad_result'
result = dict(cell_id=cell['cell_id'], status='failed' if reason else 'passed',
              failure_reason=reason, exit_status=rc, metrics=metrics)
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(int(reason is not None))
