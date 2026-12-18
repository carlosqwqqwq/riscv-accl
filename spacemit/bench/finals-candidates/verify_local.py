#!/usr/bin/env python3
"""在宿主机交叉编译并用 QEMU (VLEN=256) 核验决赛候选补丁。"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import prepare

HERE = Path(__file__).resolve().parent
REPO = prepare.REPO
TOOLCHAIN = REPO / 'lab/toolchain/toolchain/riscv'
CC = TOOLCHAIN / 'bin/riscv64-unknown-linux-gnu-gcc'
CXX = TOOLCHAIN / 'bin/riscv64-unknown-linux-gnu-g++'
SYSROOT = TOOLCHAIN / 'sysroot'
QEMU = Path('/usr/local/bin/qemu-riscv64')
if not QEMU.exists():
    QEMU = Path('qemu-riscv64')

DEFAULT_SOURCE = prepare.DEFAULT_SOURCE
DEFAULT_PATCH = REPO / 'spacemit/experiments/finals-candidate-patches/combined-finals-r1.patch'
ATTN_TEST = REPO / 'final-release/runtime/package/tests/test-attention.cpp'
MERGED_DEFAULTS_MAX_ABS_DIFF = 1e-4
MERGED_DEFAULT_DEFINES = (
    '#define SPINE_K1_DEFAULT_THREADS 8',
    '#define SPINE_K1_DEFAULT_FUSE_V2 1',
    '#define SPINE_K1_DEFAULT_SYNC_ELIDE 1',
    '#define SPINE_K1_DEFAULT_FA_GQA_V2 1',
    '#define SPINE_K1_DEFAULT_NATIVE_POOL 1',
    '#define SPINE_K1_DEFAULT_NATIVE_TCM 1',
    '#define SPINE_K1_DEFAULT_GEMM_ROUTE 1',
    '#define SPINE_K1_DEFAULT_TCM_FAST_BARRIER 1',
    '#define SPINE_K1_DEFAULT_TCM_TILE_MULT 2',
)


def validate_defaults_header(text: str) -> None:
    lines = set(text.splitlines())
    missing = [item for item in MERGED_DEFAULT_DEFINES if item not in lines]
    if missing:
        raise RuntimeError('defaults header missing: ' + ', '.join(missing))


def validate_merged_metrics(metrics: dict) -> None:
    if not metrics.get('p5_tcm_null_ok'):
        raise RuntimeError('p5 native tcm null-guard gate failed')
    if not metrics.get('p6_pair_barrier_ok'):
        raise RuntimeError('p6 pair barrier gate failed')
    if not metrics.get('p6_tiling_ok'):
        raise RuntimeError('p6 tiling gate failed')
    if not metrics.get('merged_defaults_ok'):
        raise RuntimeError('merged defaults flag gate failed')
    if not metrics.get('merged_defaults_syncs', 1) < metrics.get('merged_defaults_base_syncs', 0):
        raise RuntimeError('merged defaults fusion gate failed')
    if not metrics.get('merged_defaults_elide_syncs', 1) < metrics.get('merged_defaults_elide_base_syncs', 0):
        raise RuntimeError('merged defaults sync-elision gate failed')
    if metrics.get('merged_defaults_native_reqs') != 0:
        raise RuntimeError('merged defaults native-pool gate failed')
    if metrics.get('merged_defaults_mask') != 15:
        raise RuntimeError('merged defaults IME mask gate failed')
    if not metrics.get('merged_defaults_max_abs_diff', 1.0) < MERGED_DEFAULTS_MAX_ABS_DIFF:
        raise RuntimeError('merged defaults numerical gate failed')


def run(argv, log_path: Path, env=None, cwd=None) -> str:
    with log_path.open('w', encoding='utf-8') as f:
        proc = subprocess.run(
            list(map(str, argv)),
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=cwd,
            check=True,
            timeout=1800,
        )
    _ = proc
    return log_path.read_text(encoding='utf-8', errors='replace')


def setup_mock_spert(mock_inc: Path) -> None:
    mock_inc.mkdir(parents=True, exist_ok=True)
    header = (HERE / 'spert_mock.h').read_text(encoding='utf-8')
    (mock_inc / 'spert_mock.h').write_text(header, encoding='utf-8')
    (mock_inc / 'spert_abi.h').write_text('#include "spert_mock.h"\n', encoding='utf-8')
    (mock_inc / 'spert_engine.hpp').write_text('#include "spert_mock.h"\n', encoding='utf-8')


def compile_recipe_object(recipe_cmd: str, src: Path, obj: Path, extra_flags: list[str], log_path: Path, cwd: Path) -> None:
    argv = shlex.split(recipe_cmd)
    if '-o' in argv:
        idx = argv.index('-o')
        del argv[idx:idx + 2]
    if '-c' in argv:
        idx = argv.index('-c')
        argv[idx + 1] = str(src)
    argv = argv[:1] + extra_flags + argv[1:] + ['-c', '-o', str(obj)]
    run(argv, log_path, cwd=cwd)


def verify(source: Path, patch_path: Path, dest: Path, merged_defaults: bool = False) -> dict:
    if dest.exists():
        raise ValueError(f'destination already exists: {dest}')
    if not source.is_dir():
        raise FileNotFoundError(f'source missing: {source}')
    if not patch_path.is_file():
        raise FileNotFoundError(f'patch missing: {patch_path}')

    dest.mkdir(parents=True)
    src_copy = dest / 'source'
    shutil.copytree(source, src_copy, symlinks=True)

    patch_text = patch_path.read_text(encoding='utf-8')
    subprocess.run(
        ['patch', '-p1', '--batch', '--forward'],
        input=patch_text,
        text=True,
        cwd=src_copy,
        check=True,
        capture_output=True,
    )

    mock_inc = dest / 'mock-spert/include'
    setup_mock_spert(mock_inc)

    build = dest / 'build-rvv'
    cmake_args = [
        'cmake', '-S', src_copy, '-B', build, '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DCMAKE_SYSTEM_NAME=Linux',
        '-DCMAKE_SYSTEM_PROCESSOR=riscv64',
        f'-DCMAKE_C_COMPILER={CC}',
        f'-DCMAKE_CXX_COMPILER={CXX}',
        '-DGGML_CCACHE=OFF',
        '-DGGML_NATIVE=OFF',
        '-DGGML_CPU_REPACK=OFF',
        '-DGGML_OPENMP=OFF',
        '-DGGML_RVV=ON',
        '-DGGML_RV_ZFH=ON',
        '-DGGML_RV_ZVFH=ON',
        '-DGGML_RV_ZBA=ON',
        '-DGGML_RV_ZICBOP=ON',
        '-DLLAMA_BUILD_COMMON=OFF',
        '-DLLAMA_BUILD_TESTS=OFF',
        '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_TOOLS=OFF',
        '-DLLAMA_BUILD_APP=OFF',
        '-DLLAMA_BUILD_SERVER=OFF',
        '-DLLAMA_BUILD_UI=OFF',
    ]
    run(cmake_args, dest / 'cmake-configure.log')
    run(['cmake', '--build', build, '--target', 'ggml-cpu', '-j', '4'], dest / 'cmake-build.log')

    recipes = json.loads((build / 'compile_commands.json').read_text(encoding='utf-8'))
    cpu_c_recipe = next(r['command'] for r in recipes if r['file'].endswith('/ggml/src/ggml-cpu/ggml-cpu.c'))
    ops_cpp_recipe = next(r['command'] for r in recipes if r['file'].endswith('/ggml/src/ggml-cpu/ops.cpp'))

    # Syntax-check patched spacemit/ime.cpp with RISCV64_SPACEMIT_IME1
    ime_flags = [
        '-fsyntax-only',
        '-DGGML_USE_CPU_RISCV64_SPACEMIT',
        '-DRISCV64_SPACEMIT_IME1',
        f'-I{src_copy / "ggml/src/ggml-cpu/spacemit"}',
        f'-I{mock_inc}',
    ]
    ime_argv = shlex.split(ops_cpp_recipe)
    idx_o = ime_argv.index('-o')
    del ime_argv[idx_o:idx_o + 2]
    ime_argv[ime_argv.index('-c') + 1] = str(src_copy / 'ggml/src/ggml-cpu/spacemit/ime.cpp')
    ime_argv = ime_argv[:1] + ime_flags + ime_argv[1:]
    run(ime_argv, dest / 'ime-syntax.log', cwd=build)

    # Compile SPERT-enabled ggml-cpu.c, adapter, rvv_kernels, and spert_mock
    spert_c_obj = dest / 'ggml-cpu-spert.c.o'
    compile_recipe_object(
        cpu_c_recipe,
        src_copy / 'ggml/src/ggml-cpu/ggml-cpu.c',
        spert_c_obj,
        ['-DGGML_USE_CPU_RISCV64_SPACEMIT', f'-I{src_copy / "ggml/src/ggml-cpu/spacemit"}'],
        dest / 'spert-cpu-c.log',
        build,
    )

    adapter_obj = dest / 'spacemit_spert_adapter.cpp.o'
    compile_recipe_object(
        ops_cpp_recipe,
        src_copy / 'ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp',
        adapter_obj,
        ['-DGGML_USE_CPU_RISCV64_SPACEMIT', f'-I{src_copy / "ggml/src/ggml-cpu/spacemit"}', f'-I{mock_inc}'],
        dest / 'spert-adapter.log',
        build,
    )

    rvv_obj = dest / 'rvv_kernels.cpp.o'
    compile_recipe_object(
        ops_cpp_recipe,
        src_copy / 'ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp',
        rvv_obj,
        [f'-I{src_copy / "ggml/src/ggml-cpu/spacemit"}'],
        dest / 'rvv-kernels.log',
        build,
    )

    mock_obj = dest / 'spert_mock.cpp.o'
    compile_recipe_object(
        ops_cpp_recipe,
        HERE / 'spert_mock.cpp',
        mock_obj,
        [f'-I{src_copy / "ggml/src/ggml-cpu/spacemit"}', f'-I{mock_inc}'],
        dest / 'spert-mock.log',
        build,
    )

    test_bin = dest / 'test_finals_ops'
    test_defines = ['-DSPINE_K1_TEST_MERGED_DEFAULTS=1'] if merged_defaults else []
    run(
        [
            CXX, '-O3', '-std=c++17', '-ffp-contract=off',
            '-march=rv64gcv_zfh_zvfh_zba_zicbop', '-mabi=lp64d',
            *test_defines,
            HERE / 'test_finals_ops.cpp',
            spert_c_obj, adapter_obj, rvv_obj, mock_obj,
            f'-I{src_copy / "ggml/include"}',
            f'-I{src_copy / "ggml/src"}',
            f'-I{src_copy / "ggml/src/ggml-cpu"}',
            f'-I{mock_inc}',
            f'-L{build / "bin"}',
            '-lggml-cpu', '-lggml-base', '-pthread', '-ldl',
            '-o', test_bin,
        ],
        dest / 'test-finals-build.log',
    )

    qemu_prefix = [
        str(QEMU), '-L', str(SYSROOT),
        '-cpu', 'rv64,v=true,vlen=256,elen=64,zfh=true,zvfh=true',
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('SPINE_', 'SPACEMIT_'))}
    env['LD_LIBRARY_PATH'] = f'{build / "bin"}:{SYSROOT / "lib"}'

    test_out = run([*qemu_prefix, test_bin], dest / 'test-finals-qemu.log', env=env)
    summary_line = next(
        (line for line in test_out.splitlines() if line.startswith('JSON_SUMMARY:')),
        None,
    )
    if summary_line is None:
        raise RuntimeError('missing JSON_SUMMARY line from test_finals_ops')
    metrics = json.loads(summary_line[len('JSON_SUMMARY:'):])

    # Run existing 95-case attention regression
    attn_bin = dest / 'test-attention'
    run(
        [
            CXX, '-O2', '-std=c++17', '-ffp-contract=off',
            '-march=rv64gcv_zfh_zvfh', '-mabi=lp64d',
            ATTN_TEST,
            f'-I{src_copy / "ggml/include"}',
            f'-L{build / "bin"}',
            '-lggml-cpu', '-lggml-base', '-pthread', '-ldl',
            '-o', attn_bin,
        ],
        dest / 'test-attention-build.log',
    )
    # Keep the 95-case regression on the candidate-off paths, as recorded before defaults.
    attn_env = dict(env)
    attn_env.update({
        'SPINE_K1_FUSE_V2': '0',
        'SPINE_K1_SYNC_ELIDE': '0',
        'SPINE_K1_FA_GQA_V2': '0',
        'SPINE_K1_NATIVE_POOL': '0',
        'SPINE_K1_NATIVE_TCM': '0',
        'SPINE_K1_FAST_BARRIER': '0',
        'SPINE_K1_PERSIST_STREAM': '0',
        'SPINE_K1_FA_Q8_KV': '0',
    })
    attn_out = run([*qemu_prefix, attn_bin], dest / 'test-attention-qemu.log', env=attn_env)
    if 'PASS: 95 ' not in attn_out:
        raise RuntimeError('test-attention 95-case check did not pass')

    # Verify P3 2B medium-history (nk=128) trace dispatches to B1 and all negative checks fail as expected
    if 'K1_FA path=B1 heads=8 kv_heads=2 history=128 chunk=0:32' not in test_out:
        raise RuntimeError('P3 2B split-KV trace at nk=128 missing from test-finals-qemu.log')
    if not metrics.get('p6_pair_barrier_ok'):
        raise RuntimeError('p6 pair barrier gate failed')
    if not metrics.get('p6_tiling_ok'):
        raise RuntimeError('p6 tiling gate failed')
    if not metrics.get('all_neg_injections_rejected'):
        raise RuntimeError('negative fault-injection gate failed')
    if merged_defaults:
        validate_defaults_header(
            (src_copy / 'ggml/include/spine-k1-defaults.h').read_text(encoding='utf-8'))
        validate_merged_metrics(metrics)

    receipt = {
        'patch': str(patch_path),
        'compiler': str(CXX),
        'qemu': str(QEMU),
        'ime1_syntax_ok': True,
        'attention_95_candidate_off_pass': True,
        'p3_2b_nk128_split_kv_trace': True,
        'defaults_header_checked': merged_defaults,
        'merged_defaults_checked': merged_defaults,
        'metrics': metrics,
    }
    (dest / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='输出验证目录（不得预先存在）')
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--patch', type=Path, default=DEFAULT_PATCH)
    parser.add_argument('--merged-defaults', action='store_true',
                        help='核验固化默认开关的合并补丁')
    args = parser.parse_args()
    receipt = verify(args.source.resolve(), args.patch.resolve(), args.destination.resolve(),
                     args.merged_defaults)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
