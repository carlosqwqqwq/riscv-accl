"""Select the CPU library before the worker starts."""
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
args = sys.argv[1:]
cell = json.loads(Path(args[args.index('--cell-json') + 1]).read_text())
if cell['arm'] == 'base':
    args[args.index('--build-bin') + 1] = str(root.parent / 'k1-reads-20261221-r35/main/build/bin')
os.execv(sys.executable, [sys.executable, '-B', str(root / 'decode-worker.py'), *args])
