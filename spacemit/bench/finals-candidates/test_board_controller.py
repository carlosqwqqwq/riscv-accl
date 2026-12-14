#!/usr/bin/env python3
"""板端控制器与故障隔离归约的单元测试。"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAKE_WORKER_SRC = '''#!/usr/bin/env python3
import argparse
import json
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--cell-json', type=Path, required=True)
p.add_argument('--build-bin', type=Path, required=True)
p.add_argument('--spert-lib', type=Path, required=True)
p.add_argument('--tcm-dir', type=Path, required=True)
p.add_argument('--attempt-dir', type=Path, required=True)
args = p.parse_args()
cell = json.loads(args.cell_json.read_text(encoding='utf-8'))
mode = cell.get('test_mode', 'pass')
args.attempt_dir.mkdir(parents=True, exist_ok=True)
if mode == 'crash':
    sys.exit(134)
if mode == 'timeout':
    time.sleep(5.0)
if mode == 'truncation':
    res = {
        'cell_id': cell['cell_id'],
        'status': 'failed',
        'failure_reason': 'output_truncated:512/12',
        'metrics': {'prompt_per_second': 99.0, 'predicted_per_second': 99.0},
        'quality': {'recall_ok': True},
    }
    (args.attempt_dir / 'attempt_result.json').write_text(json.dumps(res), encoding='utf-8')
    sys.exit(2)
if mode == 'bad_quality':
    res = {
        'cell_id': cell['cell_id'],
        'status': 'failed',
        'failure_reason': 'quality_failure_recall',
        'metrics': {'prompt_per_second': 88.0, 'predicted_per_second': 88.0},
        'quality': {'recall_ok': False},
    }
    (args.attempt_dir / 'attempt_result.json').write_text(json.dumps(res), encoding='utf-8')
    sys.exit(2)
res = {
    'cell_id': cell['cell_id'],
    'status': 'passed',
    'failure_reason': None,
    'metrics': cell['fake_metrics'],
    'quality': {'recall_ok': True},
}
(args.attempt_dir / 'attempt_result.json').write_text(json.dumps(res), encoding='utf-8')
'''


class BoardControllerTest(unittest.TestCase):
    def test_abba_numeric_reduction_and_default_plan_size(self):
        ctrl = load_module('board_controller', HERE / 'board_controller.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / 'models'
            models.mkdir()
            (models / ctrl.MODEL_FILES['2B']).write_bytes(b'2b')
            (models / ctrl.MODEL_FILES['4B']).write_bytes(b'4b')
            (root / 'build-receipt.json').write_text(
                json.dumps({'libggml_cpu_sha256': 'a' * 64}), encoding='utf-8')
            default_plan = ctrl.make_default_plan(models, 18595, 'abc')
            self.assertEqual(len(default_plan['cells']), 44)
            plan_4b = ctrl.make_4b_plan(models, 18595, 'abc')
            self.assertEqual(len(plan_4b['cells']), 14)
            self.assertTrue(all(c['chatml_nothink'] for c in plan_4b['cells']))

            worker = root / 'fake_worker.py'
            worker.write_text(FAKE_WORKER_SRC, encoding='utf-8')
            m2b = str(models / ctrl.MODEL_FILES['2B'])
            plan = {
                'retry_count': 0,
                'cells': [
                    {
                        'cell_id': '01-base', 'group': 'g1', 'kind': 'timing_recall', 'model': '2B',
                        'model_path': m2b, 'arm': 'base_r1', 'threads': 4, 'kv_type': 'f16',
                        'prompt_tokens': 512, 'deadline_s': 10,
                        'fake_metrics': {'prompt_per_second': 10.0, 'predicted_per_second': 4.0, 'prompt_ms': 51200.0, 'predicted_ms': 16000.0, 'peak_vmhwm_kib': 1000},
                    },
                    {
                        'cell_id': '02-opt', 'group': 'g1', 'kind': 'timing_recall', 'model': '2B',
                        'model_path': m2b, 'arm': 'combo_f16_8c', 'threads': 8, 'kv_type': 'f16',
                        'prompt_tokens': 512, 'deadline_s': 10,
                        'fake_metrics': {'prompt_per_second': 22.0, 'predicted_per_second': 6.0, 'prompt_ms': 23272.7, 'predicted_ms': 10666.7, 'peak_vmhwm_kib': 1100},
                    },
                    {
                        'cell_id': '03-opt', 'group': 'g1', 'kind': 'timing_recall', 'model': '2B',
                        'model_path': m2b, 'arm': 'combo_f16_8c', 'threads': 8, 'kv_type': 'f16',
                        'prompt_tokens': 512, 'deadline_s': 10,
                        'fake_metrics': {'prompt_per_second': 22.0, 'predicted_per_second': 6.0, 'prompt_ms': 23272.7, 'predicted_ms': 10666.7, 'peak_vmhwm_kib': 1120},
                    },
                    {
                        'cell_id': '04-base', 'group': 'g1', 'kind': 'timing_recall', 'model': '2B',
                        'model_path': m2b, 'arm': 'base_r1', 'threads': 4, 'kv_type': 'f16',
                        'prompt_tokens': 512, 'deadline_s': 10,
                        'fake_metrics': {'prompt_per_second': 12.0, 'predicted_per_second': 4.0, 'prompt_ms': 42666.7, 'predicted_ms': 16000.0, 'peak_vmhwm_kib': 1000},
                    },
                ],
            }
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps(plan), encoding='utf-8')
            batch_dir = root / 'batch-ok'
            proc = subprocess.run(
                [
                    sys.executable, str(HERE / 'board_controller.py'),
                    '--batch-dir', str(batch_dir),
                    '--build-bin', str(root),
                    '--build-receipt', str(root / 'build-receipt.json'),
                    '--models-dir', str(models),
                    '--spert-lib', str(root),
                    '--tcm-dir', str(root),
                    '--plan-json', str(plan_path),
                    '--worker-script', str(worker),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads((batch_dir / 'summary.json').read_text(encoding='utf-8'))
            self.assertTrue(summary['gate_passed'])
            self.assertEqual(summary['counts']['passed'], 4)
            by_arm = {s['arm']: s for s in summary['arm_summaries']}
            self.assertAlmostEqual(by_arm['base_r1']['prompt_tps_median'], 11.0)
            self.assertAlmostEqual(by_arm['combo_f16_8c']['prompt_tps_median'], 22.0)
            self.assertAlmostEqual(by_arm['combo_f16_8c']['prompt_speedup_vs_base'], 2.0)
            self.assertAlmostEqual(by_arm['combo_f16_8c']['decode_speedup_vs_base'], 1.5)

    def test_failure_isolation_and_exclusion_from_averages(self):
        ctrl = load_module('board_controller', HERE / 'board_controller.py')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / 'models'
            models.mkdir()
            (root / 'build-receipt.json').write_text(
                json.dumps({'libggml_cpu_sha256': 'a' * 64}), encoding='utf-8')
            m2b = models / ctrl.MODEL_FILES['2B']
            m2b.write_bytes(b'2b')
            worker = root / 'fake_worker.py'
            worker.write_text(FAKE_WORKER_SRC, encoding='utf-8')

            plan = {
                'retry_count': 0,
                'cells': [
                    {'cell_id': '01-crash', 'group': 'g', 'kind': 'timing_recall', 'model': '2B', 'model_path': str(m2b), 'arm': 'cand', 'threads': 8, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'test_mode': 'crash'},
                    {'cell_id': '02-timeout', 'group': 'g', 'kind': 'timing_recall', 'model': '2B', 'model_path': str(m2b), 'arm': 'cand', 'threads': 8, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': -29, 'test_mode': 'timeout'},
                    {'cell_id': '03-trunc', 'group': 'g', 'kind': 'timing_recall', 'model': '2B', 'model_path': str(m2b), 'arm': 'cand', 'threads': 8, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'test_mode': 'truncation'},
                    {'cell_id': '04-qual', 'group': 'g', 'kind': 'timing_recall', 'model': '2B', 'model_path': str(m2b), 'arm': 'cand', 'threads': 8, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'test_mode': 'bad_quality'},
                    {'cell_id': '05-healthy', 'group': 'g', 'kind': 'timing_recall', 'model': '2B', 'model_path': str(m2b), 'arm': 'cand', 'threads': 8, 'kv_type': 'f16', 'prompt_tokens': 512, 'deadline_s': 5, 'test_mode': 'pass', 'fake_metrics': {'prompt_per_second': 20.0, 'predicted_per_second': 5.0, 'prompt_ms': 25600.0, 'predicted_ms': 12800.0, 'peak_vmhwm_kib': 1000}},
                ],
            }
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps(plan), encoding='utf-8')
            batch_dir = root / 'batch-faults'
            proc = subprocess.run(
                [
                    sys.executable, str(HERE / 'board_controller.py'),
                    '--batch-dir', str(batch_dir),
                    '--build-bin', str(root),
                    '--build-receipt', str(root / 'build-receipt.json'),
                    '--models-dir', str(models),
                    '--spert-lib', str(root),
                    '--tcm-dir', str(root),
                    '--plan-json', str(plan_path),
                    '--worker-script', str(worker),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            summary = json.loads((batch_dir / 'summary.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['gate_passed'])
            self.assertEqual(summary['counts'], {'passed': 1, 'failed': 4, 'incomplete': 0, 'blocked': 0, 'unattempted': 0})
            self.assertEqual(summary['records'][-1]['status'], 'passed')
            arm = summary['arm_summaries'][0]
            self.assertEqual(arm['passed_samples'], 1)
            self.assertEqual(arm['excluded_samples'], 4)
            self.assertAlmostEqual(arm['prompt_tps_median'], 20.0)

    def test_python_sum_cubes_checker(self):
        wrk = load_module('board_worker', HERE / 'board_worker.py')
        ok, _ = wrk.check_python_sum_cubes('```python\ndef sum_cubes(a, b):\n    return a**3 + b**3\n```')
        self.assertTrue(ok)
        bad, _ = wrk.check_python_sum_cubes('def sum_cubes(a, b):\n    return a + b\n')
        self.assertFalse(bad)


if __name__ == '__main__':
    unittest.main()
