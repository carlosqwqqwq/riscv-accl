"""Check memory rates with known counters and clock offsets."""
import json
from pathlib import Path
import tempfile
import unittest

from traffic import phase_bytes, report


class TrafficTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.folder = 'measure/attempts/x/'
        (self.root / self.folder).mkdir(parents=True)
        self.put('batch.exit', 0)
        self.put('clock.start', 99.99)
        self.put('clock.end', 100.01)
        self.put('plan.json', dict(cells=[dict(cell_id='x')], retry_count=0))
        self.put('measure/summary.json', dict(planned=1, gate_passed=True,
                 counts=dict(passed=1, failed=0, incomplete=0, blocked=0, unattempted=0)))
        self.cfg = dict(interval_ms=100, skip_start_ms=200, skip_end_ms=100, port='CPU', bytes_per_count=16)
        self.put('windows.json', self.cfg)
        self.put(self.folder + 'clock.json', dict(start=1, first=1.4, end=1.8))
        self.metrics = dict(client_ttft_ms=400, client_total_ms=800, prompt_per_second=10, predicted_per_second=2)
        self.save_result()
        self.rows = []
        for i in range(9):
            stamp = 101000 + 100 * i
            # The prompt uses samples 2 and 3. Decode uses samples 6 and 7.
            ms, rd, wr = {2: (90, 10000000, 3000000), 3: (102, 20000000, 3000000),
                          6: (100, 6000000, 0), 7: (100, 4000000, 0)}.get(i, (100, 1, 1))
            self.rows.append(f'S,{stamp},0,0,0,0,{ms},0\nM,{stamp},0,P0,999,99\nM,{stamp},4,CPU,{rd},{wr}\n')
        self.save_rows()

    def put(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def save_result(self, status='passed'):
        self.put(self.folder + 'attempt_result.json', dict(cell_id='x', status=status, metrics=self.metrics))

    def save_rows(self):
        (self.root / 'ddr.csv').write_text(''.join(self.rows))

    def test_rates(self):
        phases = report(self.root)['x']
        self.assertEqual(phases['prefill'], dict(samples=2, ms=192, read_bytes=480000000,
                         phase_read_bytes=480000032, phase_write_bytes=96000032,
                         write_bytes=96000000, read_GB_s=2.5, write_GB_s=0.5, read_fraction=5/6,
                         estimated_read_GB_per_token=0.25))
        self.assertEqual(phases['decode'], dict(samples=2, ms=200, read_bytes=160000000,
                         phase_read_bytes=160000032, phase_write_bytes=32,
                         write_bytes=0, read_GB_s=0.8, write_GB_s=0, read_fraction=1,
                         estimated_read_GB_per_token=0.4))

    def test_partial_samples(self):
        data = [(10, 10, 5, 5), (90, 79, 160, 80), (190, 100, 400, 300), (310, 120, 360, 60)]
        # The first phase uses 60 ms at 2 B/ms and 25 ms at 4 B/ms.
        self.assertEqual(phase_bytes(data, 30, 115), (220, 135))
        self.assertEqual(phase_bytes(data, 115, 230), (420, 245))
        self.assertEqual(phase_bytes(data, 115, 135), (80, 60))

    def test_bad_port_data(self):
        original = self.rows[4]
        for bad, reason in [('', 'gap'), (original * 2, 'port record'),
                            (original.replace('CPU', 'P1'), 'CPU count'),
                            (original.replace('S,', 'M,'), 'controller record'),
                            (original.replace('CPU,1', 'CPU,-1'), 'counters')]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, reason):
                self.rows[4] = bad
                self.save_rows()
                report(self.root)

    def test_clock(self):
        (self.root / 'clock.start').write_text('1797571627.226524')
        (self.root / 'clock.end').write_text('1797571627.326524')
        with self.assertRaisesRegex(ValueError, 'clock drift'):
            report(self.root)
        self.put('clock.start', 99.99)
        self.put('clock.end', 100.01)
        self.rows.pop()
        self.save_rows()
        with self.assertRaisesRegex(ValueError, 'sample coverage'):
            report(self.root)
        self.metrics['client_ttft_ms'] = 401
        self.save_result()
        with self.assertRaisesRegex(ValueError, 'client clock'):
            report(self.root)

    def test_variable_duration(self):
        original = self.rows[2]
        for bad in ['', original.replace(',90,0', ',700,0')]:
            self.rows[2] = bad
            self.save_rows()
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'gap'):
                report(self.root)

    def test_config(self):
        for key, value, reason in [('skip_start_ms', 0, 'window margins'), ('bytes_per_count', 0, 'sample units'),
                                   ('bytes_per_count', float('inf'), 'sample units'), ('interval_ms', 0, 'sample units'),
                                   ('skip_end_ms', 300, 'empty prefill')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                self.put('windows.json', dict(self.cfg, **{key: value}))
                report(self.root)

    def test_failed_run(self):
        self.metrics['predicted_per_second'] = 0
        self.save_result()
        with self.assertRaisesRegex(ValueError, 'decode totals'):
            report(self.root)
        self.save_result('failed')
        with self.assertRaisesRegex(ValueError, 'x'):
            report(self.root)
        self.put('batch.exit', 1)
        with self.assertRaisesRegex(ValueError, 'board run'):
            report(self.root)
        self.put('measure/summary.json', dict(gate_passed=False))
        with self.assertRaisesRegex(ValueError, 'batch'):
            report(self.root)
