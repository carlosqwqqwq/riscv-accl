"""Check the two cluster clocks with known completion times."""
import unittest

from cluster_times import MICROBATCH, expected_shapes, summarize, timed_blocks


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.up = 'blk.0.ffn_up.weight'
        self.down = 'blk.1.ffn_down.weight'
        self.shapes = {self.up: (2048, 6144, 1152), self.down: (6144, 2048, 384)}
        self.log = self.block(0, 20)

    def block(self, offset, first_end):
        log = [f'split-prefill {self.up} {MICROBATCH} 1152',
               f'finish 0 {self.up} 2 2048 6144 1152 1 2']
        for rank, (start, end) in enumerate([(6, first_end), (4, 18), (5, 22), (8, 27)]):
            log.append(f'finish {rank} {self.up} {MICROBATCH} 2048 6144 1152 {offset+1}000 {offset+3}000')
            log.append(f'finish {rank} {self.down} {MICROBATCH} 6144 2048 384 {offset+start}000 {offset+end}000')
        return log

    def results(self, log):
        return list(summarize(timed_blocks(log, 4, self.shapes, MICROBATCH)))

    def test_model_shapes(self):
        cell = dict(model='2B', split_defaults=True, env_extra={})
        shapes = expected_shapes(cell, MICROBATCH)
        self.assertEqual({name: shapes[name] for name in self.shapes}, self.shapes)
        self.assertEqual(expected_shapes(dict(cell, model='4B'), MICROBATCH)[self.down], (9216, 2560, 448))

    def test_decode(self):
        cell = dict(model='2B', split_defaults=True, env_extra={})
        shapes = expected_shapes(cell, 1)
        log = [f'split-run {self.up}']
        for line in self.log[2:]:
            log.append(line.replace(f'weight {MICROBATCH} ', 'weight 1 ')
                       .replace(' 1152 ', ' 3072 ').replace(' 384 ', ' 1024 '))
        subset = {name: shapes[name] for name in self.shapes}
        groups = timed_blocks(self.log + log, 4, subset, 1)
        self.assertEqual(list(summarize(groups)), [(6144, 2048, 1024, 1, 23, 7)])

    def test_span_and_gap(self):
        self.assertEqual(self.results(self.log), [(6144, 2048, 384, 1, 23, 7)])
        second = self.block(40, 30)
        self.assertEqual(self.results(second), [(6144, 2048, 384, 1, 26, -3)])
        self.assertEqual(self.results(self.log + second), [(6144, 2048, 384, 2, 24.5, 2)])

    def test_projection_count(self):
        cell = dict(model='4B', split_defaults=True, env_extra={'SPINE_K1_SPLIT_HEAD': '1'})
        name = 'token_embd.weight'
        self.assertNotIn(name, expected_shapes(cell, MICROBATCH))
        shapes = expected_shapes(cell, 1)
        subset = {key: shapes[key] for key in (self.up, name)}
        log = [f'split-run {self.up}']
        for rank in range(8):
            log.append(f'finish {rank} {self.up} 1 2560 9216 4608 1000 2000')
        for start, stride in [(3, 2), (20, 1)]:
            log.append(f'split-head {name} 124160')
            for rank in range(8):
                end = start + stride * (rank + 1)
                log.append(f'finish {rank} {name} 1 2560 248320 124160 {start}000 {end}000')
        full = ['processing task,'] + log
        self.assertEqual(list(summarize(timed_blocks(full, 8, subset, 1))), [(2560, 248320, 124160, 2, 12, 6)])
        # Check all timestamps. Exclude the first projection from the request.
        warm = log[:18] + ['processing task,'] + log[18:]
        self.assertEqual(list(summarize(timed_blocks(warm, 8, subset, 1))), [(2560, 248320, 124160, 1, 8, 4)])
        with self.assertRaisesRegex(ValueError, 'matrix count'):
            timed_blocks(full[:-8], 8, subset, 1)
        with self.assertRaises(ValueError):
            timed_blocks(full[:-1], 8, subset, 1)

    def test_partial_records(self):
        for log in [self.log[1:], self.log[:1], self.log[:-1]]:
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.results(log)

    def test_bad_clock(self):
        log = self.log[:-1] + [self.log[-1].replace('27000', '7000')]
        shifted = self.log.copy()
        shifted[-2:] = self.block(1000, 20)[-2:]
        for data in (log, self.log + self.log, shifted):
            with self.assertRaisesRegex(ValueError, 'clock'):
                self.results(data)

    def test_bad_shape_on_all_ranks(self):
        for old, new in [('2048 6144 1152', '2048 6144 64'), ('6144 2048', '-1 2048')]:
            with self.assertRaisesRegex(ValueError, 'matrix shape'):
                self.results([line.replace(old, new) for line in self.log])

    def test_rank_mismatch(self):
        log = self.log.copy()
        log[-1] = log[-1].replace(f'{self.down} {MICROBATCH} 6144 2048 384',
                                  f'{self.up} {MICROBATCH} 2048 6144 1152')
        with self.assertRaisesRegex(ValueError, 'rank mismatch'):
            self.results(log)
