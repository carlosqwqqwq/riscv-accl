#!/usr/bin/env bash
# 在 K1 开发板 tmux 共用锁下增量构建 libggml-cpu.so.0.16.0、执行默认关回归、故障注入预检与 ABBA 评测。
set -euo pipefail

[[ -n ${TMUX:-} && ${K1_PACKAGE_LOCK_FD:-} == 9 && -e /proc/$$/fd/9 ]] || {
    echo 'Use with-lock.sh in tmux.' >&2
    exit 2
}

WORK=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_PKG=${K1_BASE_PKG:-$HOME/Projects/riscv-accl-bench-2026-09-27/k1-final-20261128-r1}
MODELS=${K1_MODELS_DIR:-$HOME/Projects/spacemit-llama/models}
SPERT_LIB=${K1_SPERT_LIB:-$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib}
TCM_DIR=${K1_TCM_DIR:-$HOME/Projects/llm-bench/.toolchain/spine-tcm}
PORT=${K1_BENCH_PORT:-18595}

PATCHED="$WORK/patched-src"
OBJ="$WORK/obj"
BIN="$WORK/build/bin"

BATCH_DIR=${K1_BATCH_DIR:-$WORK/batch-r2}

if [[ ! -f "$WORK/build-receipt.json" || ! -f "$WORK/regression-tests.json" ]]; then
rm -rf "$PATCHED" "$OBJ" "$WORK/build"
mkdir -p "$PATCHED" "$OBJ" "$BIN"

python3 - "$BASE_PKG/source" "$PATCHED" "$WORK/combined-finals-r1.patch" <<'PY'
import pathlib, shutil, subprocess, sys
src, dst, patch_file = map(pathlib.Path, sys.argv[1:])
shutil.copytree(src / 'ggml/src/ggml-cpu', dst / 'ggml/src/ggml-cpu', dirs_exist_ok=True)
subprocess.run(['patch', '-p1', '--batch', '--forward'], input=patch_file.read_text(), text=True, cwd=dst, check=True)
PY

python3 - "$BASE_PKG" "$PATCHED" "$OBJ" "$BIN" <<'PY'
import pathlib, shlex, subprocess, sys
base_pkg, patched, obj, out_bin = map(pathlib.Path, sys.argv[1:])
src_root = base_pkg / 'source'
bld_root = base_pkg / 'build'
lines = subprocess.check_output(['ninja', '-C', str(bld_root), '-t', 'commands', 'bin/libggml-cpu.so.0.16.0'], text=True).splitlines()

units = [
    ('ggml/src/ggml-cpu/ggml-cpu.c', 'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o', 'ggml-cpu.c.o'),
    ('ggml/src/ggml-cpu/ops.cpp', 'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ops.cpp.o', 'ops.cpp.o'),
    ('ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp', 'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/spacemit/spacemit_spert_adapter.cpp.o', 'spacemit_spert_adapter.cpp.o'),
    ('ggml/src/ggml-cpu/spacemit/ime.cpp', 'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/spacemit/ime.cpp.o', 'ime.cpp.o'),
    ('ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp', 'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/spacemit/rvv_kernels.cpp.o', 'rvv_kernels.cpp.o'),
]

cmds = []
link_matches = [l for l in lines if '-soname,libggml-cpu.so.0 ' in l]
assert len(link_matches) == 1
link_cmd = link_matches[0].replace('-o bin/libggml-cpu.so.0.16.0', '-o ' + shlex.quote(str(out_bin / 'libggml-cpu.so.0.16.0')))

old_cpu_dir = str(src_root / 'ggml/src/ggml-cpu')
new_cpu_dir = str(patched / 'ggml/src/ggml-cpu')

for rel_src, rel_obj, obj_name in units:
    full_src = str(src_root / rel_src)
    matches = [l for l in lines if l.endswith(full_src) and ' -c ' in l]
    assert len(matches) == 1, f'missing compile cmd for {rel_src}'
    cmd = matches[0].replace(rel_obj, str(obj / obj_name)).replace(old_cpu_dir, new_cpu_dir)
    cmds.append(cmd)
    link_cmd = link_cmd.replace(rel_obj, str(obj / obj_name))

cmds.append(link_cmd)
build_sh = obj.parent / 'compile-cpu.sh'
build_sh.write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd ' + shlex.quote(str(bld_root)) + '\n' + '\n'.join(cmds) + '\n', encoding='utf-8')
PY

bash "$WORK/compile-cpu.sh"
ln -sf libggml-cpu.so.0.16.0 "$BIN/libggml-cpu.so.0"
ln -sf libggml-cpu.so.0 "$BIN/libggml-cpu.so"

for f in "$BASE_PKG/build/bin"/*; do
    name=$(basename "$f")
    if [[ "$name" == libggml-cpu.so* ]]; then
        continue
    fi
    ln -sf "$f" "$BIN/$name"
done

python3 - "$WORK" "$BIN" "$SPERT_LIB" "$TCM_DIR" <<'PY'
import hashlib, json, pathlib, sys
work, bin_dir, spert_lib, tcm_dir = map(pathlib.Path, sys.argv[1:])
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1048576), b''):
            h.update(ch)
    return h.hexdigest()
receipt = {
    'patch_sha256': sha(work / 'combined-finals-r1.patch'),
    'libggml_cpu_sha256': sha(bin_dir / 'libggml-cpu.so.0.16.0'),
    'llama_server_sha256': sha((bin_dir / 'llama-server').resolve()),
    'libspert_sha256': sha((spert_lib / 'libspert.so.0.6.2').resolve()),
    'libspine_tcm_sha256': sha((tcm_dir / 'libspine_tcm.so.3.0.1').resolve()),
}
(work / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps(receipt, indent=2))
PY

echo "== Running default-off regression tests =="
python3 - "$BIN" "$BASE_PKG/build/bin" "$SPERT_LIB" "$TCM_DIR" "$WORK/regression-tests.json" "$WORK/dumps" <<'PY'
import hashlib, json, os, pathlib, subprocess, sys
bin_dir, base_bin, spert_lib, tcm_dir, out_path, dump_dir = map(pathlib.Path, sys.argv[1:])
dump_dir.mkdir(parents=True, exist_ok=True)
base_env = {k: v for k, v in os.environ.items() if not k.startswith(('SPINE_', 'SPACEMIT_', 'GGML_', 'LLAMA_', 'OMP_', 'GOMP_', 'KMP_'))}
cand_env = dict(base_env, LD_LIBRARY_PATH=f'{bin_dir}:{tcm_dir}:{spert_lib}')
ref_env = dict(base_env, LD_LIBRARY_PATH=f'{base_bin}:{tcm_dir}:{spert_lib}')

tests = [
    ('test-route', ['--dump', str(dump_dir / 'cand-route.bin')], ['--dump', str(dump_dir / 'ref-route.bin')]),
    ('test-attention', ['--dump', str(dump_dir / 'cand-attn.bin')], ['--dump', str(dump_dir / 'ref-attn.bin')]),
    ('test-ssm', ['3', '--dump', str(dump_dir / 'cand-ssm.bin')], ['3', '--dump', str(dump_dir / 'ref-ssm.bin')]),
    ('test-gdn', ['--dump', str(dump_dir / 'cand-gdn.bin')], ['--dump', str(dump_dir / 'ref-gdn.bin')]),
]
results = {}
for name, c_args, r_args in tests:
    cp = subprocess.run([str(bin_dir / name), *c_args], env=cand_env, capture_output=True, text=True, check=True)
    rp = subprocess.run([str(base_bin / name), *r_args], env=ref_env, capture_output=True, text=True, check=True)
    cand_sha = hashlib.sha256(pathlib.Path(c_args[-1]).read_bytes()).hexdigest()
    ref_sha = hashlib.sha256(pathlib.Path(r_args[-1]).read_bytes()).hexdigest()
    assert cand_sha == ref_sha, f'{name} dump mismatch: {cand_sha} != {ref_sha}'
    results[name] = {'returncode': cp.returncode, 'dump_sha256': cand_sha, 'matches_r1': True}
out_path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
print('REGRESSION OK (bitwise match with r1):', list(results.keys()))
PY
fi

echo "== Running preflight failure-injection test =="
python3 - "$WORK" "$BIN" "$MODELS" "$SPERT_LIB" "$TCM_DIR" <<'PY'
import json, pathlib, subprocess, sys
work, bin_dir, models_dir, spert_lib, tcm_dir = map(pathlib.Path, sys.argv[1:])
preflight = work / 'preflight-injection'
if not preflight.exists():
    fake_worker = work / 'preflight_worker.py'
    fake_worker.write_text('''#!/usr/bin/env python3
import argparse, json, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for a in ('--cell-json', '--build-bin', '--spert-lib', '--tcm-dir', '--attempt-dir'):
    p.add_argument(a, type=Path, required=True)
args = p.parse_args()
cell = json.loads(args.cell_json.read_text())
args.attempt_dir.mkdir(parents=True, exist_ok=True)
m = cell['fault_mode']
if m == 'crash': sys.exit(134)
if m == 'timeout': time.sleep(40.0)
if m == 'truncation':
    (args.attempt_dir / 'attempt_result.json').write_text(json.dumps({'cell_id': cell['cell_id'], 'status': 'failed', 'failure_reason': 'output_truncated:512/12', 'metrics': {}, 'quality': {}}))
    sys.exit(2)
if m == 'bad_quality':
    (args.attempt_dir / 'attempt_result.json').write_text(json.dumps({'cell_id': cell['cell_id'], 'status': 'failed', 'failure_reason': 'quality_failure_recall', 'metrics': {}, 'quality': {'recall_ok': False}}))
    sys.exit(2)
(args.attempt_dir / 'attempt_result.json').write_text(json.dumps({'cell_id': cell['cell_id'], 'status': 'passed', 'failure_reason': None, 'metrics': {'prompt_per_second': 10.0, 'predicted_per_second': 4.0}, 'quality': {'recall_ok': True}}))
''')
    m2b = str(models_dir / 'Qwen3.5-2B-MTP-Q4_0-embQ4_0-dv64k.gguf')
    plan = {'retry_count': 0, 'cells': [
        {'cell_id': '01-crash', 'group': 'pf', 'kind': 'timing_recall', 'model': '2B', 'model_path': m2b, 'arm': 'a', 'threads': 4, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'fault_mode': 'crash'},
        {'cell_id': '02-timeout', 'group': 'pf', 'kind': 'timing_recall', 'model': '2B', 'model_path': m2b, 'arm': 'a', 'threads': 4, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': -28, 'fault_mode': 'timeout'},
        {'cell_id': '03-trunc', 'group': 'pf', 'kind': 'timing_recall', 'model': '2B', 'model_path': m2b, 'arm': 'a', 'threads': 4, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'fault_mode': 'truncation'},
        {'cell_id': '04-qual', 'group': 'pf', 'kind': 'timing_recall', 'model': '2B', 'model_path': m2b, 'arm': 'a', 'threads': 4, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'fault_mode': 'bad_quality'},
        {'cell_id': '05-healthy', 'group': 'pf', 'kind': 'timing_recall', 'model': '2B', 'model_path': m2b, 'arm': 'a', 'threads': 4, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'fault_mode': 'pass'},
    ]}
    plan_p = work / 'preflight-plan.json'
    plan_p.write_text(json.dumps(plan, indent=2))
    proc = subprocess.run([
        sys.executable, str(work / 'board_controller.py'),
        '--batch-dir', str(preflight),
        '--build-bin', str(bin_dir),
        '--models-dir', str(models_dir),
        '--spert-lib', str(spert_lib),
        '--tcm-dir', str(tcm_dir),
        '--plan-json', str(plan_p),
        '--worker-script', str(fake_worker),
    ], check=False)
    assert proc.returncode != 0, 'preflight gate must fail'
    summary = json.loads((preflight / 'summary.json').read_text())
    assert summary['counts'] == {'passed': 1, 'failed': 4, 'incomplete': 0, 'blocked': 0, 'unattempted': 0}
    assert summary['records'][-1]['status'] == 'passed'
    print('PREFLIGHT ISOLATION OK')
PY

echo "== Running 44-cell ABBA + quality batch ($BATCH_DIR) =="
python3 "$WORK/board_controller.py" \
    --batch-dir "$BATCH_DIR" \
    --build-bin "$BIN" \
    --models-dir "$MODELS" \
    --spert-lib "$SPERT_LIB" \
    --tcm-dir "$TCM_DIR" \
    --port "$PORT"
