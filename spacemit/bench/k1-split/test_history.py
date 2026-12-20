"""Test the history-split attention worker with fixed outputs and failed processes."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

DIR = Path(__file__).resolve().parent / 'attention'
sys.path.insert(0, str(DIR.parent))
from attention.history_result import make_plan, parse_result
from attention.check_history import check

ACCEPTED = DIR.parents[2] / 'reports/raw/k1-history-20261221-r21-op'

LONG = '8 32 1000 causal 0 f16 65536 0.0001 1 4 4 8 2'
SHORT = '8 32 128 causal 0 f16 65536 0.0001 1 1 1 8 2'
PLAN = make_plan(LONG + '\n' + SHORT + '\nend 2\n')
BASE, CELL, SHORT_BASE, SHORT_SPLIT = PLAN
GROUP = 'SPINE_FA_WIDE_GQA: GQA K/V-shared wide RVV attention enabled (G=1)'
SPLIT_GROUP = GROUP.replace('G=1', 'G=4')
PARTS = 'SPINE_FA_WIDE_GQA: history split across 4 parts (G=4)'
LINE = 'history 8 32 1000 causal 0 f16 65536 0.000001\n'


class HistoryTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual([c['arm'] for c in PLAN], ['base', 'split', 'base', 'split'])
        self.assertEqual(CELL['cell_id'], '02-8h-32q-1000-causal-0-f16-split')
        self.assertEqual((BASE['base_group'], CELL['split_group'], CELL['parts']), (1, 4, 4))
        self.assertEqual((CELL['threads'], CELL['kv_heads'], CELL['model']), (8, 2, '2B'))
        self.assertEqual(CELL['tolerance'], 1e-4)
        self.assertEqual((SHORT_BASE['base_group'], SHORT_SPLIT['split_group'], SHORT_SPLIT['parts']), (1, 1, 1))
        self.assertEqual(SHORT_SPLIT['cell_id'], '04-8h-32q-128-causal-0-f16-split')
        for text in ('', LONG, 'end 0', LONG + '\nend 2', LONG + ' extra\nend 1', LONG.replace(' 4 4', ' 4')):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, 'incomplete_plan|wrong_plan_field_count'):
                    make_plan(text)

    def test_dispatch(self):
        self.assertEqual(parse_result(CELL, LINE, SPLIT_GROUP + '\n' + PARTS + '\n'),
                         dict(max_error=1e-6))
        self.assertEqual(parse_result(CELL, LINE, PARTS + '\n' + SPLIT_GROUP + '\n')['max_error'], 1e-6)
        self.assertEqual(parse_result(BASE, LINE, GROUP + '\n')['max_error'], 1e-6)
        self.assertEqual(parse_result(SHORT_SPLIT, LINE.replace('1000', '128'), GROUP + '\n')['max_error'], 1e-6)
        for trace in ('', GROUP, SPLIT_GROUP, SPLIT_GROUP + '\n' + PARTS + '\n' + PARTS,
                      SPLIT_GROUP + '\n' + PARTS.replace('4 parts', '2 parts'),
                      GROUP + '\n' + PARTS, SPLIT_GROUP + '\n' + PARTS.replace('(G=4)', '(G=2)')):
            with self.subTest(trace=trace), self.assertRaisesRegex(ValueError, 'wrong_dispatch'):
                parse_result(CELL, LINE, trace)

    def test_bad_values(self):
        for line in ('', LINE[:-4], LINE[:-11], LINE.replace('65536', '65535'),
                     LINE.replace('0.000001', '0.01'), LINE.replace('0.000001', 'nan'),
                     LINE.replace('0.000001', 'inf'), LINE.replace('history', 'attention'),
                     LINE.replace('causal', 'part')):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_result(CELL, line, SPLIT_GROUP + '\n' + PARTS + '\n')

    def test_worker_keeps_logs_and_exit(self):
        cases = [
            ('echo partial; exit 9', 'history_exit_9', 9),
            ('echo partial; exec /bin/sleep 5', 'history_timeout', None),
            ('echo partial', 'wrong_field_count', 0),
            (f"echo '{LINE.strip()}'", 'wrong_dispatch', 0),
            (f"echo '{LINE.strip()}'; echo '{SPLIT_GROUP}' >&2; echo '{PARTS}' >&2", None, 0),
        ]
        for script, reason, code in cases:
            with self.subTest(reason=reason), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / 'cell').write_text(json.dumps(dict(CELL, deadline_s=1)))
                probe = folder / 'history'
                probe.write_text('#!/bin/sh\n' + script + '\n')
                probe.chmod(0o700)
                run = subprocess.run([sys.executable, '-B', DIR / 'history-worker.py', '--cell-json', 'cell',
                                      '--attempt-dir', 'out', '--build-bin', '.', '--spert-lib', '.',
                                      '--tcm-dir', '.'], cwd=tmp, timeout=10)
                result = json.loads((folder / 'out/attempt_result.json').read_text())
                self.assertEqual((run.returncode, result['failure_reason'], result['exit_status']),
                                 (int(reason is not None), reason, code))
                self.assertEqual(result['status'], 'failed' if reason else 'passed')
                self.assertEqual((folder / 'out/output.log').read_text().strip(),
                                 'partial' if 'partial' in script else LINE.strip())
                if reason is None:
                    self.assertEqual(result['metrics']['max_error'], 1e-6)

    def test_recheck_records(self):
        self.assertEqual(check(ACCEPTED),
                         dict(cells=66, values=5771264, worst=5.62816858e-05, parts_lines=30))
        with TemporaryDirectory() as tmp:
            batch = Path(tmp) / 'batch'
            shutil.copytree(ACCEPTED, batch)
            result = batch / 'measure/attempts/01-8h-32q-256-causal-0-f16-base/attempt_result.json'
            data = json.loads(result.read_text())
            data['status'] = 'failed'
            result.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'status'):
                check(batch)


if __name__ == '__main__':
    unittest.main()
