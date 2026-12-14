#!/usr/bin/env python3
"""K1 板端 ABBA 评测控制器：冻结计划、逐项故障隔离、增量记录与门禁归约。"""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from board_worker import GIB_KIB, save_json, sha256_file  # noqa: E402

MIN_FREE_BYTES = GIB_KIB * 1024
STATUSES = ('passed', 'failed', 'incomplete', 'blocked', 'unattempted')

MODEL_FILES = {
    '2B': 'Qwen3.5-2B-MTP-Q4_0-embQ4_0-dv64k.gguf',
    '4B': 'Qwen3.5-4B-MTP-Q4_0-embQ4_0-dv64k.gguf',
}


def expected_cpu_sha256_from_receipt(receipt: Path) -> str:
    """Read the build-time library hash. The controller does not hash the same file it checks."""
    if not receipt.is_file():
        raise SystemExit(f'build receipt missing: {receipt}')
    data = json.loads(receipt.read_text(encoding='utf-8'))
    sha = str(data.get('libggml_cpu_sha256') or '')
    if len(sha) != 64:
        raise SystemExit(f'build receipt has no valid libggml_cpu_sha256: {receipt}')
    return sha


def abba_order(arms: list[dict]) -> list[dict]:
    return list(arms) + list(reversed(arms))


def make_default_plan(models_dir: Path, port: int, expected_cpu_sha256: str) -> dict:
    m2b = str(models_dir / MODEL_FILES['2B'])
    m4b = str(models_dir / MODEL_FILES['4B'])
    cells: list[dict] = []
    idx = 0

    def add_cell(group: str, model: str, model_path: str, arm: str, threads: int,
                 kv_type: str, prompt_tokens: int, env_extra: dict[str, str],
                 kind: str = 'timing_recall', deadline_s: int = 900) -> None:
        nonlocal idx
        idx += 1
        cells.append({
            'cell_id': f'{idx:02d}-{model}-{group}-{arm}',
            'group': group,
            'kind': kind,
            'model': model,
            'model_path': model_path,
            'arm': arm,
            'threads': threads,
            'kv_type': kv_type,
            'prompt_tokens': prompt_tokens,
            'n_predict': 64,
            'context': 12288,
            'port': port,
            'deadline_s': deadline_s,
            'chatml_nothink': True,
            'expected_cpu_sha256': expected_cpu_sha256,
            'env_extra': dict(env_extra),
        })

    # 1. 2B p=512 full ablation (8 arms x 2 ABBA = 16 cells)
    arms_2b_512 = [
        ('base_r1', 4, 'f16', {}),
        ('p1_fuse_elide', 4, 'f16', {'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1'}),
        ('p2_persist', 4, 'f16', {'SPINE_K1_PERSIST_STREAM': '1'}),
        ('p3_gqa_v2', 4, 'f16', {'SPINE_K1_FA_GQA_V2': '1'}),
        ('p5_fast_barrier', 4, 'f16', {'SPINE_K1_FAST_BARRIER': '1'}),
        ('p5_native_4c', 4, 'f16', {'SPINE_K1_NATIVE_POOL': '1'}),
        ('p5_hetero_8c', 8, 'f16', {'SPINE_K1_NATIVE_POOL': '1'}),
        ('combo_f16_8c', 8, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
    ]
    for arm, th, kv, env in abba_order(arms_2b_512):
        add_cell('2b_p512', '2B', m2b, arm, th, kv, 512, env, deadline_s=600)

    # 2. 2B p=2048 long-context F16 & Q8_0 (5 arms x 2 ABBA = 10 cells)
    arms_2b_2048 = [
        ('base_r1_f16', 4, 'f16', {}),
        ('combo_f16_8c', 8, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
        ('base_r1_q8_generic', 4, 'q8_0', {}),
        ('p4_q8_4c', 4, 'q8_0', {'SPINE_K1_FA_Q8_KV': '1', 'SPINE_K1_FA_GQA_V2': '1'}),
        ('combo_q8_8c', 8, 'q8_0', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_FA_Q8_KV': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
    ]
    for arm, th, kv, env in abba_order(arms_2b_2048):
        add_cell('2b_p2048', '2B', m2b, arm, th, kv, 2048, env, deadline_s=900)

    # 3. 4B p=512 (3 arms x 2 ABBA = 6 cells)
    arms_4b_512 = [
        ('base_r1_f16', 4, 'f16', {}),
        ('combo_f16_4c', 4, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
        ('combo_f16_8c', 8, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
    ]
    for arm, th, kv, env in abba_order(arms_4b_512):
        add_cell('4b_p512', '4B', m4b, arm, th, kv, 512, env, deadline_s=900)

    # 4. 4B p=2048 (3 arms x 2 ABBA = 6 cells)
    arms_4b_2048 = [
        ('base_r1_f16', 4, 'f16', {}),
        ('combo_f16_8c', 8, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
        ('combo_q8_8c', 8, 'q8_0', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_FA_Q8_KV': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
    ]
    for arm, th, kv, env in abba_order(arms_4b_2048):
        add_cell('4b_p2048', '4B', m4b, arm, th, kv, 2048, env, deadline_s=1500)

    # 5. Natural multi-task quality gate (6 cells)
    qual_arms = [
        ('base_r1_f16', 4, 'f16', {}),
        ('combo_f16_8c', 8, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
        ('combo_q8_8c', 8, 'q8_0', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_FA_Q8_KV': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
    ]
    for model, mpath in (('2B', m2b), ('4B', m4b)):
        for arm, th, kv, env in qual_arms:
            add_cell('quality', model, mpath, arm, th, kv, 0, env, kind='natural_quality', deadline_s=600)

    return {'retry_count': 0, 'cells': cells}


def make_4b_plan(models_dir: Path, port: int, expected_cpu_sha256: str) -> dict:
    m4b = str(models_dir / MODEL_FILES['4B'])
    cells: list[dict] = []
    idx = 0

    def add_cell(group: str, arm: str, threads: int, kv_type: str,
                 prompt_tokens: int, env_extra: dict[str, str], deadline_s: int) -> None:
        nonlocal idx
        idx += 1
        cells.append({
            'cell_id': f'{idx:02d}-4B-{group}-{arm}',
            'group': group,
            'kind': 'timing_recall',
            'model': '4B',
            'model_path': m4b,
            'arm': arm,
            'threads': threads,
            'kv_type': kv_type,
            'prompt_tokens': prompt_tokens,
            'n_predict': 64,
            'context': 12288,
            'port': port,
            'deadline_s': deadline_s,
            'chatml_nothink': True,
            'expected_cpu_sha256': expected_cpu_sha256,
            'env_extra': dict(env_extra),
        })

    arms_4b_512 = [
        ('base_r1_f16', 4, 'f16', {}),
        ('combo_f16_4c', 4, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
        ('combo_f16_8c', 8, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
    ]
    for arm, th, kv, env in abba_order(arms_4b_512):
        add_cell('4b_p512', arm, th, kv, 512, env, 900)

    arms_4b_2048 = [
        ('base_r1_f16', 4, 'f16', {}),
        ('combo_f16_8c', 8, 'f16', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
        ('base_r1_q8_generic', 4, 'q8_0', {}),
        ('combo_q8_8c', 8, 'q8_0', {
            'SPINE_K1_FUSE_V2': '1', 'SPINE_K1_SYNC_ELIDE': '1',
            'SPINE_K1_FA_GQA_V2': '1', 'SPINE_K1_FA_Q8_KV': '1', 'SPINE_K1_NATIVE_POOL': '1',
        }),
    ]
    for arm, th, kv, env in abba_order(arms_4b_2048):
        add_cell('4b_p2048', arm, th, kv, 2048, env, 1500)

    return {'retry_count': 0, 'cells': cells}


def reduce_results(cells: list[dict], records: list[dict]) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for rec in records:
        if rec['kind'] != 'timing_recall':
            continue
        key = (rec['group'], rec['model'], rec['prompt_tokens'], rec['kv_type'], rec['arm'])
        groups.setdefault(key, []).append(rec)

    arm_summaries: list[dict] = []
    baseline_by_group: dict[str, dict] = {}

    for key, items in groups.items():
        group, model, prompt_tokens, kv_type, arm = key
        passed = [r for r in items if r['status'] == 'passed']
        excluded = len(items) - len(passed)
        prompt_tps = [r['metrics']['prompt_per_second'] for r in passed if r.get('metrics', {}).get('prompt_per_second')]
        decode_tps = [r['metrics']['predicted_per_second'] for r in passed if r.get('metrics', {}).get('predicted_per_second')]
        prompt_ms = [r['metrics']['prompt_ms'] for r in passed if r.get('metrics', {}).get('prompt_ms')]
        decode_ms = [r['metrics']['predicted_ms'] for r in passed if r.get('metrics', {}).get('predicted_ms')]
        ttft_ms = [r['metrics']['client_ttft_ms'] for r in passed if r.get('metrics', {}).get('client_ttft_ms')]
        hwm_kib = [r['metrics']['peak_vmhwm_kib'] for r in passed if r.get('metrics', {}).get('peak_vmhwm_kib')]

        entry = {
            'group': group,
            'model': model,
            'prompt_tokens': prompt_tokens,
            'kv_type': kv_type,
            'arm': arm,
            'planned_samples': len(items),
            'passed_samples': len(passed),
            'excluded_samples': excluded,
            'quality_passed': sum(1 for r in passed if (r.get('quality') or {}).get('recall_ok') is True),
            'quality_failed': sum(1 for r in items if (r.get('quality') or {}).get('recall_ok') is False),
            'prompt_tps_median': statistics.median(prompt_tps) if prompt_tps else None,
            'prompt_tps_min': min(prompt_tps) if prompt_tps else None,
            'prompt_tps_max': max(prompt_tps) if prompt_tps else None,
            'decode_tps_median': statistics.median(decode_tps) if decode_tps else None,
            'decode_tps_min': min(decode_tps) if decode_tps else None,
            'decode_tps_max': max(decode_tps) if decode_tps else None,
            'prompt_ms_median': statistics.median(prompt_ms) if prompt_ms else None,
            'decode_ms_median': statistics.median(decode_ms) if decode_ms else None,
            'ttft_ms_median': statistics.median(ttft_ms) if ttft_ms else None,
            'peak_vmhwm_kib_max': max(hwm_kib) if hwm_kib else None,
            'prompt_speedup_vs_base': None,
            'decode_speedup_vs_base': None,
        }
        if arm in ('base_r1', 'base_r1_f16') and kv_type == 'f16':
            baseline_by_group[group] = entry
        arm_summaries.append(entry)

    for entry in arm_summaries:
        base = baseline_by_group.get(entry['group'])
        if base and base['prompt_tps_median'] and entry['prompt_tps_median']:
            entry['prompt_speedup_vs_base'] = entry['prompt_tps_median'] / base['prompt_tps_median']
        if base and base['decode_tps_median'] and entry['decode_tps_median']:
            entry['decode_speedup_vs_base'] = entry['decode_tps_median'] / base['decode_tps_median']

    counts = {s: 0 for s in STATUSES}
    for rec in records:
        counts[rec['status']] += 1
    if len(records) < len(cells):
        counts['unattempted'] += len(cells) - len(records)

    planned = len(cells)
    assert sum(counts.values()) == planned
    gate_passed = (counts['passed'] == planned)
    return {
        'planned': planned,
        'counts': counts,
        'gate_passed': gate_passed,
        'arm_summaries': arm_summaries,
        'records': records,
    }


def run_batch(batch_dir: Path, plan: dict, build_bin: Path, spert_lib: Path, tcm_dir: Path,
              worker_script: Path) -> dict:
    batch_dir.mkdir(parents=True, exist_ok=False)
    attempts_root = batch_dir / 'attempts'
    attempts_root.mkdir()

    save_json(batch_dir / 'plan.json', plan)
    manifest = {
        'controller': str(HERE / 'board_controller.py'),
        'controller_sha256': sha256_file(HERE / 'board_controller.py'),
        'worker': str(worker_script),
        'worker_sha256': sha256_file(worker_script),
        'plan_sha256': sha256_file(batch_dir / 'plan.json'),
        'build_bin': str(build_bin),
        'spert_lib': str(spert_lib),
        'tcm_dir': str(tcm_dir),
    }
    save_json(batch_dir / 'manifest.json', manifest)

    cells = plan['cells']
    records: list[dict] = []
    disk_exhausted = False

    for cell in cells:
        cell_dir = attempts_root / cell['cell_id']
        cell_json_path = batch_dir / 'attempts' / f"{cell['cell_id']}.cell.json"
        save_json(cell_json_path, cell)

        rec = {
            'cell_id': cell['cell_id'],
            'group': cell['group'],
            'kind': cell['kind'],
            'model': cell['model'],
            'arm': cell['arm'],
            'threads': cell['threads'],
            'kv_type': cell['kv_type'],
            'prompt_tokens': cell['prompt_tokens'],
            'status': 'unattempted',
            'failure_reason': None,
            'exit_status': None,
            'metrics': {},
            'quality': {},
        }

        if disk_exhausted:
            rec['status'] = 'blocked'
            rec['failure_reason'] = 'disk_free_below_1gib'
        elif shutil.disk_usage(batch_dir).free < MIN_FREE_BYTES:
            disk_exhausted = True
            rec['status'] = 'blocked'
            rec['failure_reason'] = 'disk_free_below_1gib'
        elif cell.get('model_path') and not Path(cell['model_path']).is_file():
            rec['status'] = 'blocked'
            rec['failure_reason'] = f"model_missing:{cell['model_path']}"
        else:
            cmd = [
                sys.executable,
                str(worker_script),
                '--cell-json', str(cell_json_path),
                '--build-bin', str(build_bin),
                '--spert-lib', str(spert_lib),
                '--tcm-dir', str(tcm_dir),
                '--attempt-dir', str(cell_dir),
            ]
            timeout_s = float(cell.get('deadline_s', 900)) + 30.0
            try:
                proc = subprocess.run(cmd, timeout=timeout_s, capture_output=True, text=True)
                rec['exit_status'] = proc.returncode
                if proc.stdout:
                    (batch_dir / 'attempts' / f"{cell['cell_id']}.stdout.log").write_text(proc.stdout, encoding='utf-8')
                if proc.stderr:
                    (batch_dir / 'attempts' / f"{cell['cell_id']}.stderr.log").write_text(proc.stderr, encoding='utf-8')
                result_file = cell_dir / 'attempt_result.json'
                if result_file.is_file():
                    wres = json.loads(result_file.read_text(encoding='utf-8'))
                    rec['metrics'] = wres.get('metrics', {})
                    rec['quality'] = wres.get('quality', {})
                    rec['failure_reason'] = wres.get('failure_reason')
                    if proc.returncode == 0 and wres.get('status') == 'passed':
                        rec['status'] = 'passed'
                    else:
                        rec['status'] = 'failed'
                        if not rec['failure_reason']:
                            rec['failure_reason'] = f'worker_exit_{proc.returncode}'
                else:
                    rec['status'] = 'failed'
                    rec['failure_reason'] = f'worker_crash_exit_{proc.returncode}'
            except subprocess.TimeoutExpired:
                rec['status'] = 'failed'
                rec['failure_reason'] = 'controller_timeout'
                rec['exit_status'] = -1
            if rec['status'] != 'passed' and cell.get('port'):
                subprocess.run(['pkill', '-9', '-f', f"llama-server.*--port {cell['port']}"], check=False)

        records.append(rec)
        progress = reduce_results(cells, records)
        save_json(batch_dir / 'progress.json', {
            'planned': progress['planned'],
            'completed': len(records),
            'counts': progress['counts'],
            'records': records,
        })

    summary = reduce_results(cells, records)
    save_json(batch_dir / 'summary.json', summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', type=Path, required=True)
    parser.add_argument('--build-bin', type=Path, required=True)
    parser.add_argument('--models-dir', type=Path, required=True)
    parser.add_argument('--spert-lib', type=Path, required=True)
    parser.add_argument('--tcm-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18595)
    parser.add_argument('--plan-json', type=Path)
    parser.add_argument('--build-receipt', type=Path, default=None)
    parser.add_argument('--suite', choices=('full', '4b'), default='full')
    parser.add_argument('--worker-script', type=Path, default=HERE / 'board_worker.py')
    args = parser.parse_args()

    receipt = args.build_receipt or (args.build_bin.parent.parent / 'build-receipt.json')
    expected_sha = expected_cpu_sha256_from_receipt(receipt)
    if args.plan_json:
        plan = json.loads(args.plan_json.read_text(encoding='utf-8'))
    elif args.suite == '4b':
        plan = make_4b_plan(args.models_dir.resolve(), args.port, expected_sha)
    else:
        plan = make_default_plan(args.models_dir.resolve(), args.port, expected_sha)

    summary = run_batch(
        args.batch_dir.resolve(),
        plan,
        args.build_bin.resolve(),
        args.spert_lib.resolve(),
        args.tcm_dir.resolve(),
        args.worker_script.resolve(),
    )
    print(json.dumps({
        'planned': summary['planned'],
        'counts': summary['counts'],
        'gate_passed': summary['gate_passed'],
    }, indent=2))
    return 0 if summary['gate_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
