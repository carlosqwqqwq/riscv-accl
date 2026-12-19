"""Fault-injection tests for the raw-record audit script."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

MAIN_DIR = Path(__file__).resolve().parent
RAW_DIR = MAIN_DIR.parents[2] / 'spacemit/reports/raw/k1-split-20261219-r1/main'
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

import audit as mod


class AuditTests(unittest.TestCase):
    def copy_main(self, tmp: Path) -> Path:
        shutil.copytree(RAW_DIR / 'run', tmp / 'run')
        shutil.copytree(RAW_DIR / 'injection', tmp / 'injection')
        shutil.copy2(RAW_DIR / 'build-receipt.json', tmp / 'build-receipt.json')
        return tmp / 'run'

    def assert_fault(self, mutate, expected_label: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = self.copy_main(Path(td))
            mutate(run_dir)
            with self.assertRaises(ValueError) as ctx:
                mod.audit(run_dir)
            self.assertEqual(str(ctx.exception), expected_label)

    def test_valid_run_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = self.copy_main(Path(td))
            mod.audit(run_dir)

    def test_scope_peak_over_limit(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '02-2B-split' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['memory']['scope_peak'] = data['memory']['scope_limit'] + 1
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'scope_peak')

    def test_used_peak_over_budget(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '08-4B-split' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['memory']['used_peak'] = mod.BUDGET
            csv_p = p.with_name('memory.csv')
            lines = csv_p.read_text().splitlines()
            cols = lines[1].split(',')
            cols[1] = str(mod.BUDGET)
            lines[1] = ','.join(cols)
            csv_p.write_text('\n'.join(lines) + '\n')
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'board')

    def test_hwm_over_cap(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '08-4B-split' / 'attempt_result.json'
            data = json.loads(p.read_text())
            over_kib = mod.CAP // 1024 + 1
            data['memory']['hwm'] = over_kib * 1024
            csv_p = p.with_name('memory.csv')
            lines = csv_p.read_text().splitlines()
            cols = lines[1].split(',')
            cols[3] = str(over_kib)
            lines[1] = ','.join(cols)
            csv_p.write_text('\n'.join(lines) + '\n')
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'hwm')

    def test_missing_split_pack(self) -> None:
        def mutate(run_dir: Path) -> None:
            log_p = run_dir / 'attempts' / '02-2B-split' / 'server.log'
            lines = log_p.read_text().splitlines()
            removed = False
            kept = []
            for line in lines:
                if not removed and line.startswith('split-pack blk.0.ffn_up.weight '):
                    removed = True
                    continue
                kept.append(line)
            log_p.write_text('\n'.join(kept) + '\n')

        self.assert_fault(mutate, 'pack')

    def test_missing_split_run(self) -> None:
        def mutate(run_dir: Path) -> None:
            log_p = run_dir / 'attempts' / '02-2B-split' / 'server.log'
            lines = [line for line in log_p.read_text().splitlines()
                     if line != 'split-run blk.0.ffn_up.weight']
            log_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'split_run_up')

    def test_truncated_sse(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '01-2B-base' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].startswith('data:'):
                    obj = json.loads(lines[i][5:])
                    obj['truncated'] = True
                    lines[i] = 'data: ' + json.dumps(obj)
                    break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'stream')

    def test_timing_stop_type_eos(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '01-2B-base' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].startswith('data:'):
                    obj = json.loads(lines[i][5:])
                    obj['stop_type'] = 'eos'
                    lines[i] = 'data: ' + json.dumps(obj)
                    break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'recall')

    def test_wrong_chat_reply(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '06-2B-split-chat' / '1' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i, line in enumerate(lines):
                if line.startswith('data:'):
                    obj = json.loads(line[5:])
                    if obj.get('content'):
                        obj['content'] = '000000'
                        lines[i] = 'data: ' + json.dumps(obj)
                        break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'chat')

    def test_chat_stop_type_limit(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '06-2B-split-chat' / '0' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].startswith('data:'):
                    obj = json.loads(lines[i][5:])
                    obj['stop_type'] = 'limit'
                    lines[i] = 'data: ' + json.dumps(obj)
                    break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'chat')

    def test_tampered_predicted_rate(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '02-2B-split' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['metrics']['predicted_per_second'] = 99.0
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'rate')

    def test_mismatched_cpu_sha256(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir.parent / 'build-receipt.json'
            data = json.loads(p.read_text())
            data['libggml_cpu_sha256'] = '0' * 64
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, '01-2B-base_sha256')

    def test_nonzero_server_exit(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '01-2B-base' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['server_exit'] = 1
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, '01-2B-base_server')

    def test_injection_gate_passed(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir.parent / 'injection' / 'summary.json'
            data = json.loads(p.read_text())
            data['gate_passed'] = True
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'injection_gate')

    def test_token_list_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '02-2B-split' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].startswith('data:'):
                    obj = json.loads(lines[i][5:])
                    if obj.get('tokens'):
                        obj['tokens'][-1] += 1
                        lines[i] = 'data: ' + json.dumps(obj)
                        break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'tokens')


if __name__ == '__main__':
    unittest.main()
