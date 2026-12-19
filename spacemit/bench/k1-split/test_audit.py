"""Fault-injection tests for the raw-record audit script."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

MAIN_DIR = Path(__file__).resolve().parent
RAW_DIR = MAIN_DIR.parents[2] / 'spacemit/reports/raw/k1-split-20261219-r2/main'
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

    def test_scope_limit_invalid(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '01-2B-base' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['memory']['swap_limit'] = 1
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'scope')

    def test_idle_over_reserve(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '01-2B-base' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['memory']['idle'] = mod.RESERVE + 1
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'idle')

    def test_packed_bytes_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '02-2B-split' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['memory']['packed'] += 1
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'packed_bytes')

    def test_unexpected_split_run(self) -> None:
        def mutate(run_dir: Path) -> None:
            log_p = run_dir / 'attempts' / '01-2B-base' / 'server.log'
            log_p.write_text(log_p.read_text() + 'split-run blk.0.ffn_up.weight\n')

        self.assert_fault(mutate, 'unexpected_split_run')

    def test_injection_record_status(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir.parent / 'injection' / 'summary.json'
            data = json.loads(p.read_text())
            data['records'][0]['status'] = 'passed'
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'injection_records')

    def test_short_token_list(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '01-2B-base' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i, line in enumerate(lines):
                if line.startswith('data:'):
                    obj = json.loads(line[5:])
                    if obj.get('tokens'):
                        obj['tokens'] = []
                        lines[i] = 'data: ' + json.dumps(obj)
                        break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'output_length')

    def test_timing_count_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '01-2B-base' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].startswith('data:'):
                    obj = json.loads(lines[i][5:])
                    if 'timings' in obj:
                        obj['timings']['predicted_n'] = 31
                        lines[i] = 'data: ' + json.dumps(obj)
                        break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'length')

    def test_zero_duration(self) -> None:
        def mutate(run_dir: Path) -> None:
            sse_p = run_dir / 'attempts' / '01-2B-base' / 'output.sse'
            lines = sse_p.read_text().splitlines()
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].startswith('data:'):
                    obj = json.loads(lines[i][5:])
                    if 'timings' in obj:
                        obj['timings']['predicted_ms'] = 0.0
                        lines[i] = 'data: ' + json.dumps(obj)
                        break
            sse_p.write_text('\n'.join(lines) + '\n')

        self.assert_fault(mutate, 'duration')

    def test_client_latency_order(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '01-2B-base' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['metrics']['client_ttft_ms'] = data['metrics']['client_total_ms'] + 1
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'client')

    def test_batch_gate_closed(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'summary.json'
            data = json.loads(p.read_text())
            data['gate_passed'] = False
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'batch')

    def test_attempt_status_failed(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '01-2B-base' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['status'] = 'failed'
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, '01-2B-base')

    def test_library_path_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '01-2B-base' / 'attempt_result.json'
            data = json.loads(p.read_text())
            data['library'] = '/tmp/libggml-cpu.so.0.16.0'
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, '01-2B-base_library')

    def test_pair_order_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'plan.json'
            plan = json.loads(p.read_text())
            cells = plan['cells']
            first = next(i for i, c in enumerate(cells) if c['cell_id'] == '02-2B-split')
            second = next(i for i, c in enumerate(cells) if c['cell_id'] == '04-2B-base')
            cells[first], cells[second] = cells[second], cells[first]
            p.write_text(json.dumps(plan))

        self.assert_fault(mutate, 'pairs')

    def test_request_payload_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '02-2B-split' / 'request.json'
            data = json.loads(p.read_text())
            data['seed'] = 43
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, '02-2B-split_request')

    def test_request_tokens_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir / 'attempts' / '02-2B-split' / 'request.json'
            data = json.loads(p.read_text())
            data['prompt'][0] += 1
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'requests')

    def test_missing_build_receipt(self) -> None:
        def mutate(run_dir: Path) -> None:
            (run_dir.parent / 'build-receipt.json').unlink()

        self.assert_fault(mutate, 'receipt')

    def test_missing_injection_summary(self) -> None:
        def mutate(run_dir: Path) -> None:
            (run_dir.parent / 'injection' / 'summary.json').unlink()

        self.assert_fault(mutate, 'injection')

    def test_injection_failure_reason_absent(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir.parent / 'injection' / 'summary.json'
            data = json.loads(p.read_text())
            data['records'][0]['failure_reason'] = None
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'injection_reason')

    def test_injection_failure_reason_wrong_fault(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir.parent / 'injection' / 'summary.json'
            data = json.loads(p.read_text())
            data['records'][1]['failure_reason'] = 'worker_crash_exit_134'
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'injection_reason')

    def test_patch_sha256_mismatch(self) -> None:
        def mutate(run_dir: Path) -> None:
            p = run_dir.parent / 'build-receipt.json'
            data = json.loads(p.read_text())
            data['patch_sha256'] = '0' * 64
            p.write_text(json.dumps(data))

        self.assert_fault(mutate, 'patch_sha256')


class ScopePeakTests(unittest.TestCase):
    def record(self, **changes):
        data = dict(scope_limit=6999998464, swap_limit=0, idle=650000000,
                    scope_sample_peak=1898336256, scope_kernel_peak=1898078208,
                    scope_peak=1898336256, used_peak=2540000000, hwm=2974920704)
        data.update(changes)
        return data

    def rows(self, scope=1898336256):
        return [dict(scope_B=str(1898078208), used_B='2540000000', hwm_KiB='2905195'),
                dict(scope_B=str(scope), used_B='2540000000', hwm_KiB='2905196')]

    def test_both_peaks_within_limit(self):
        mod.check_memory(self.record(), self.rows())

    def test_sampled_peak_over_limit(self):
        record = self.record(scope_sample_peak=6999998465, scope_peak=6999998465)
        with self.assertRaisesRegex(ValueError, 'scope_peak'):
            mod.check_memory(record, self.rows(scope=6999998465))

    def test_kernel_peak_over_limit(self):
        record = self.record(scope_kernel_peak=6999998465, scope_peak=6999998465)
        with self.assertRaisesRegex(ValueError, 'scope_peak'):
            mod.check_memory(record, self.rows())

    def test_sample_record_differs_from_csv(self):
        with self.assertRaisesRegex(ValueError, 'scope_sample_peak'):
            mod.check_memory(self.record(), self.rows(scope=1898336257))

    def test_recorded_peak_not_larger_value(self):
        with self.assertRaisesRegex(ValueError, 'scope_peak'):
            mod.check_memory(self.record(scope_peak=1898078208), self.rows())


if __name__ == '__main__':
    unittest.main()
