"""Test the K1 probe worker with fixed outputs and failed processes."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

DIR = Path(__file__).resolve().parent / 'attention'
sys.path.insert(0, str(DIR.parent))
from attention.probe_result import make_plan, parse_result

CELL = dict(cell_id='test', heads=8, prompt_tokens=8192, kv_heads=2, arm='q8_0',
            threads=8, values=6144, tolerance=0.002, deadline_s=3)
LINE = 'q8_0 8 8192 6144 0.000001 11.125000\n'
GROUP = 'SPINE_FA_WIDE_GQA: GQA K/V-shared wide RVV attention enabled (G=1)'
TRACE = '\n'.join(
    f'K1_FA path=B1-Q8 heads=8 kv_heads=2 history=8192 chunk={start}:{end} worker={i} workers=8'
    for i, (start, end) in enumerate([(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096),
                                      (4096, 5120), (5120, 6144), (6144, 7168), (7168, 8192)]))


class ProbeTests(unittest.TestCase):
    def test_plan(self):
        row = '8 8192 q8_0 8 2 6144 0.002\n'
        cells = make_plan(row + 'end 1\n')
        self.assertEqual(cells[0]['cell_id'], '01-2B-8192-q8_0')
        self.assertEqual(cells[0]['values'], 6144)
        self.assertEqual(cells[0]['kv_type'], 'q8_0')
        for text in ('', row, 'end 0', row + 'end 2', row * 2 + 'end 1'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'incomplete_plan'):
                make_plan(text)

    def test_times(self):
        self.assertEqual(parse_result(CELL, LINE, TRACE),
                         dict(max_error=1e-6, ms=11.125, stages_ms=[]))
        f16 = dict(CELL, arm='f16')
        result = parse_result(f16, LINE.replace('q8_0', 'f16'), TRACE.replace('B1-Q8', 'B1'))
        self.assertEqual(result['ms'], 11.125)
        profile = dict(CELL, arm='profile', values=65536)
        result = parse_result(profile, 'profile 8 8192 65536 1e-7 25 0 1 2 3 4 5 6\n', GROUP)
        self.assertEqual(result, dict(max_error=1e-7, ms=25., stages_ms=[0, 1, 2, 3, 4, 5, 6]))
        packed = parse_result(dict(profile, arm='packed'), 'packed 8 8192 65536 0 22 3 0 0 0 0 0 0\n', GROUP)
        self.assertEqual(packed['stages_ms'][0], 3.)

    def test_bad_group(self):
        split = dict(CELL, arm='split', values=65536)
        line = 'split 8 8192 65536 0 22 0 0 0 0 0 0 0\n'
        expected = GROUP.replace('G=1', 'G=4')
        for trace in (GROUP, expected + '\n' + GROUP, expected + '\n' + expected):
            with self.subTest(trace=trace), self.assertRaisesRegex(ValueError, 'wrong_group'):
                parse_result(split, line, trace)
        self.assertEqual(parse_result(split, line, expected)['ms'], 22.)

    def test_bad_trace(self):
        for trace in ('', TRACE.replace('B1-Q8', 'reference'), TRACE.replace('0:1024', '1:1024'),
                      TRACE.replace('worker=1', 'worker=0'), TRACE + '\n' + TRACE):
            with self.subTest(trace=trace), self.assertRaisesRegex(ValueError, 'wrong_dispatch'):
                parse_result(CELL, LINE, trace)

    def test_bad_values(self):
        for line in ('', LINE[:-8], LINE[:-5], LINE.replace('6144', '6143'), LINE.replace('8192', '2048'),
                     LINE.replace('0.000001', '0.01'), LINE.replace('0.000001', 'nan'),
                     LINE.replace('11.125000', 'inf'), LINE.replace('11.125', '0')):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_result(CELL, line, TRACE)
        for bad in ('0', 'nan', '-1'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'invalid_stage_time'):
                parse_result(dict(CELL, arm='profile'), f'profile 8 8192 6144 0 25 0 1 2 3 4 {bad} 6\n', GROUP)

    def test_worker_keeps_logs_and_exit(self):
        cases = [
            ('echo partial; exit 9', 'probe_exit_9', 9),
            ('echo partial; exec /bin/sleep 5', 'probe_timeout', None),
            ('echo partial', 'wrong_field_count', 0),
            (f"echo '{LINE.strip()}'", 'wrong_dispatch', 0),
            (f"echo '{LINE.strip()}'; echo '{TRACE}' >&2", None, 0),
        ]
        for script, reason, code in cases:
            with self.subTest(reason=reason), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / 'cell').write_text(json.dumps(dict(CELL, deadline_s=1)))
                probe = folder / 'probe'
                probe.write_text('#!/bin/sh\n' + script + '\n')
                probe.chmod(0o700)
                run = subprocess.run([sys.executable, '-B', DIR / 'probe-worker.py', '--cell-json', 'cell',
                                      '--attempt-dir', 'out', '--build-bin', '.', '--spert-lib', '.',
                                      '--tcm-dir', '.'], cwd=tmp, timeout=10)
                result = json.loads((folder / 'out/attempt_result.json').read_text())
                self.assertEqual((run.returncode, result['failure_reason'], result['exit_status']),
                                 (int(reason is not None), reason, code))
                self.assertEqual(result['status'], 'failed' if reason else 'passed')
                self.assertEqual((folder / 'out/output.log').read_text().strip(),
                                 'partial' if 'partial' in script else LINE.strip())
                if reason is None:
                    self.assertEqual(result['metrics']['ms'], 11.125)

    def test_keep_records(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'before.txt').write_text('first')
            script = folder / 'run.sh'
            script.write_bytes((DIR / 'run.sh').read_bytes())
            for args in [['invalid'], ['decode', 'extra']]:
                run = subprocess.run(['bash', script, *args], capture_output=True, timeout=5)
                self.assertEqual(run.returncode, 2)
                self.assertFalse((folder / '.started').exists())
            (folder / '.started').mkdir()
            run = subprocess.run(['bash', script], capture_output=True, timeout=5)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b'.started', run.stderr)
            self.assertEqual((folder / 'before.txt').read_text(), 'first')
