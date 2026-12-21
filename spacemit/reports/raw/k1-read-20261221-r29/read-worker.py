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
src = Path.cwd().parent / 'k1-memory-bandwidth-20261030-r1'
sys.path.insert(0, str(src / 'tools/memory-bandwidth'))
from bandwidth import parse_read, READ_ROUNDS

cmd = ['timeout', str(cell['deadline_s']), str(src / 'memory-read'), str(cell['mib']),
       cell['cpus'], str(READ_ROUNDS), '1']
with (folder / 'output.log').open('xb') as out, (folder / 'error.log').open('xb') as err,         (folder / 'times.log').open('x') as times:
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc:
        for line in proc.stdout:
            print(time.monotonic(), file=times, flush=True)
            out.write(line)
            out.flush()
        rc = proc.wait()
metrics = {}
reason = None
if rc:
    reason = f'read_exit_{rc}'
else:
    try:
        rows = parse_read((folder / 'output.log').read_text(), cell)
    except ValueError as exc:
        reason = str(exc)
    else:
        metrics = dict(rates=[row['GB_per_s'] for row in rows])
result = dict(cell_id=cell['cell_id'], status='failed' if reason else 'passed',
              failure_reason=reason, exit_status=rc, metrics=metrics)
with (folder / 'attempt_result.json').open('x') as f:
    json.dump(result, f)
raise SystemExit(int(reason is not None))
