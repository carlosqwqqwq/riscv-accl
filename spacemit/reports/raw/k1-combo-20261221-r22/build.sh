#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -C
mkdir main
b=$(dirname "$PWD")
exec 8<>"$b/document-quality-suite.lock"
flock -w 120 8
trap 'rc=$?; echo "$rc" > build.exit' EXIT
base="$b/k1-history-20261221-r21/main"
test "$(cat "$b/k1-history-20261221-r21-smoke/batch.exit")" = 0
cp -a "$base"/{obj,build,patched-src,operator.sh,test-prefill.cpp} main/
for patch in 2026-12-20-k1-duo.patch 2026-12-20-k1-combo-defaults.patch; do
    patch --batch -F0 -d main/patched-src -p1 < "$patch"
done
python3 -B - <<'PY'
from pathlib import Path
import shlex
root=Path.cwd()
old=root.parent/'k1-finals-merged-20261218-r1'
cpu=(old/'compile-cpu.sh').read_text().splitlines()
server=(old/'compile-server.sh').read_text().splitlines()
compile=[cpu[4],cpu[6],server[6]]
links=[cpu[8],server[10],server[12],server[13].replace(' -o bin/llama-server ',f' -o {root}/main/build/bin/llama-server ')]
cmd=['#!/bin/bash','set -eu',cpu[2]]
for i,c in enumerate(compile):
    cmd.extend([f'{c} &',f'pid{i}=$!'])
cmd.append('rc=0')
for i in range(len(compile)):
    cmd.append(f'wait "$pid{i}" || rc=$?')
cmd.extend(['test "$rc" = 0',*links])
script='\n'.join(cmd).replace(str(old),str(root/'main'))+'\n'
for l in script.splitlines():
    t=shlex.split(l)
    for opt in ('-o','-MF','-f','qc'):
        if opt in t:
            path=Path(t[t.index(opt)+1])
            assert path.is_relative_to(root/'main'),path
with open('compile.sh','x') as f:
    f.write(script)
PY
bash compile.sh > compile.log 2>&1
(cd main && bash operator.sh) > operator.log 2> operator.err
grep -Fx 'K=256 N=2048 checked=391168 errors=0' operator.log
grep -Fx 'split-duo active' operator.err
python3 -B - <<'PY'
from pathlib import Path
import json,hashlib
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
with open('build-receipt.json','x') as f:
    json.dump(dict(libggml_cpu_sha256=digest('main/build/bin/libggml-cpu.so.0.16.0'),patch_sha256=digest('2026-12-20-k1-combo-defaults.patch')),f,indent=2)
PY
