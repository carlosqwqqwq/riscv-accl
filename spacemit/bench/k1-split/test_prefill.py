"""Check the split logs against the recorded model dimensions."""
import copy
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'finals-candidates'))
from worker import check_split

RAW = HERE.parents[1] / 'reports/raw/k1-split-20261219-r4/main/run'


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((RAW / 'plan.json').read_text())['cells']
        self.cell = self.plan[1]
        self.cell['env_extra'].update(SPINE_K1_SPLIT_PACK='1', SPINE_K1_SPLIT_PREFILL='3')
        self.lines = self.log(self.cell)
        self.widths = dict(ffn_gate=1152, ffn_up=1152, ffn_down=384, attn_qkv=1152,
                           attn_gate=384, ssm_out=384)
        for op, cols in self.widths.items():
            self.lines.insert(0, f'split-prefill blk.0.{op}.weight 2 {cols}')
            self.lines.append(f'split-pack-threads blk.0.{op}.weight 8')
            self.lines.extend([f'split-prefill blk.0.{op}.weight 32 {cols}'] * 8)

    def log(self, cell):
        return (RAW / 'attempts' / cell['cell_id'] / 'server.log').read_text().splitlines()

    def test_counts_and_bytes(self):
        self.assertEqual(check_split(self.cell, self.lines, None), (385744896, 282))
        for idx, expected in [(0, (0, 0)), (5, (1002700800, 282))]:
            cell = self.plan[idx]
            self.assertEqual(check_split(cell, self.log(cell), None), expected)

    def test_missing_decodes(self):
        for op in self.widths:
            with self.subTest(op=op):
                logs = [s for s in self.lines if s != f'split-run blk.0.{op}.weight']
                with self.assertRaisesRegex(RuntimeError, 'missing_split_' + op.removeprefix('ffn_')):
                    check_split(self.cell, logs, None)

    def test_output_head(self):
        from worker import split_shapes
        for idx, count, extra, total in [(1, 150, 143032320, 528777216), (6, 200, 178790400, 1181491200)]:
            cell = self.plan[idx]
            lines = self.lines if idx == 1 else self.log(cell)
            head = 'split-head token_embd.weight 124160'
            pack = f'split-pack token_embd.weight {extra}'
            calls = [head] * 48
            for bad in [lines + calls, [head] + lines, lines + ['split-head']]:
                with self.assertRaisesRegex(RuntimeError, 'output_head'):
                    check_split(cell, bad, None)
            cell['env_extra']['SPINE_K1_SPLIT_HEAD'] = '11'
            with self.assertRaisesRegex(RuntimeError, 'head_setting'):
                check_split(cell, lines, None)
            cell['env_extra']['SPINE_K1_SPLIT_HEAD'] = '1'
            self.assertEqual(len(split_shapes(cell)), count)
            self.assertEqual(check_split(cell, lines + [pack] + calls, None), (total, 282))
            self.assertEqual(check_split(cell, [head] + lines + [pack] + calls, None), (total, 282))
            compact = dict(cell, compact_head=True)
            zero = 'split-pack token_embd.weight 0'
            self.assertEqual(check_split(compact, lines + [zero] + calls, None), (total - extra, 282))
            with self.assertRaisesRegex(RuntimeError, 'head_setting'):
                check_split(dict(cell, compact_head='0'), lines + [zero] + calls, None)
            for mode, setting in [('0', '1'), ('1', '1'), ('2', '0'), ('2', None)]:
                env = dict(cell['env_extra'], SPINE_K1_SPLIT_FFN=mode)
                if setting is None:
                    del env['SPINE_K1_SPLIT_HEAD']
                else:
                    env['SPINE_K1_SPLIT_HEAD'] = setting
                with self.assertRaisesRegex(RuntimeError, 'head_setting'):
                    check_split(dict(compact, env_extra=env), lines if mode == '2' else [], None)
            with self.assertRaisesRegex(RuntimeError, 'split_pack'):
                check_split(compact, lines + [pack] + calls, None)
            with self.assertRaisesRegex(RuntimeError, 'split_pack'):
                check_split(cell, lines + [zero] + calls, None)
            with self.assertRaisesRegex(RuntimeError, 'split_pack'):
                check_split(cell, lines + calls, None)
            for bad in [calls[1:], calls + [head], calls + ['split-head'], calls[1:] + [head.replace('124160', '124096')]]:
                with self.assertRaisesRegex(RuntimeError, 'output_head'):
                    check_split(cell, lines + [pack] + bad, None)
                with self.assertRaisesRegex(RuntimeError, 'output_head'):
                    check_split(compact, lines + [zero] + bad, None)

    def test_compact_layers(self):
        from worker import prefill_columns, split_layout
        for idx, total, full_total, key, out in [
            (1, 241532928, 385744896, 221184, 737280),
            (6, 634355712, 1002700800, 460800, 1916928),
        ]:
            cell = self.plan[idx]
            env = cell['env_extra']
            env.update(SPINE_K1_SPLIT_PREFILL='3', SPINE_K1_COMPACT_LAYERS='1')
            packs, widths = split_layout(cell)
            self.assertEqual(sum(packs.values()), total)
            self.assertEqual(packs['blk.3.attn_k.weight'], key)
            self.assertEqual(packs['blk.3.attn_output.weight'], out)
            base_lines = self.lines if idx == 1 else self.log(cell)
            if idx != 1:
                base_lines = list(base_lines)
                for op, n in widths.items():
                    cols = prefill_columns(n, 3)
                    base_lines.insert(0, f'split-prefill blk.0.{op}.weight 2 {cols}')
                    base_lines.extend([f'split-prefill blk.0.{op}.weight 32 {cols}'] * 8)
            compact_log = [f'split-pack {name} {size}' for name, size in packs.items()] + [
                s for s in base_lines if not s.startswith('split-pack ')
            ]
            self.assertEqual(check_split(cell, compact_log, None), (total, 282))
            both_cell = dict(cell, compact_head=True, env_extra=dict(env, SPINE_K1_SPLIT_HEAD='1'))
            head_calls = ['split-head token_embd.weight 124160'] * 48
            self.assertEqual(
                check_split(both_cell, compact_log + ['split-pack token_embd.weight 0'] + head_calls, None),
                (total, 282),
            )
            full_cell = dict(cell, env_extra=dict(env, SPINE_K1_SPLIT_PREFILL='0'))
            full_packs, _ = split_layout(full_cell)
            self.assertEqual(sum(full_packs.values()), full_total)
            with self.assertRaisesRegex(RuntimeError, 'split_pack'):
                check_split(cell, base_lines, None)
            env['SPINE_K1_COMPACT_LAYERS'] = '11'
            with self.assertRaisesRegex(RuntimeError, 'layer_setting'):
                check_split(cell, base_lines, None)

    def test_compact_defaults(self):
        from worker import prefill_columns, split_layout
        for idx, total, full_total in [(1, 241532928, 385744896), (6, 634355712, 1002700800)]:
            cell = dict(self.plan[idx], split_defaults=True, compact_defaults=True, env_extra={})
            packs, widths = split_layout(cell)
            self.assertEqual(sum(packs.values()), total)
            self.assertEqual(packs['token_embd.weight'], 0)
            base_lines = self.lines if idx == 1 else self.log(cell)
            if idx != 1:
                base_lines = list(base_lines)
                for op, n in widths.items():
                    cols = prefill_columns(n, 3)
                    base_lines.insert(0, f'split-prefill blk.0.{op}.weight 2 {cols}')
                    base_lines.append(f'split-pack-threads blk.0.{op}.weight 8')
                    base_lines.extend([f'split-prefill blk.0.{op}.weight 32 {cols}'] * 8)
            default_log = [f'split-pack {name} {size}' for name, size in packs.items()] + [
                s for s in base_lines if not s.startswith('split-pack ')
            ] + ['split-head token_embd.weight 124160'] * 48
            self.assertEqual(check_split(cell, default_log, None), (total, 282))

            opt_out = dict(cell, env_extra={'SPINE_K1_SPLIT_HEAD': '0', 'SPINE_K1_COMPACT_LAYERS': '0'})
            opt_packs, _ = split_layout(opt_out)
            self.assertEqual(sum(opt_packs.values()), full_total)
            self.assertNotIn('token_embd.weight', opt_packs)
            opt_log = [f'split-pack {name} {size}' for name, size in opt_packs.items()] + [
                s for s in base_lines if not s.startswith('split-pack ')
            ]
            self.assertEqual(check_split(opt_out, opt_log, None), (full_total, 282))

            with self.assertRaisesRegex(RuntimeError, 'head_setting'):
                check_split(dict(cell, env_extra={'SPINE_K1_SPLIT_HEAD': '2'}), default_log, None)
            with self.assertRaisesRegex(RuntimeError, 'layer_setting'):
                check_split(dict(cell, env_extra={'SPINE_K1_COMPACT_LAYERS': '2'}), default_log, None)

    def test_pack(self):
        for prefix, reason in [('split-pack ', 'split_pack'), ('split-pack-threads ', 'parallel_pack')]:
            with self.subTest(prefix=prefix):
                with self.assertRaisesRegex(RuntimeError, reason):
                    check_split(self.cell, [s for s in self.lines if not s.startswith(prefix)], None)

    def test_wrong_width(self):
        logs = [s.replace('weight 32 1152', 'weight 32 0') for s in self.lines]
        with self.assertRaisesRegex(RuntimeError, 'prefill_shape'):
            check_split(self.cell, logs, None)

    def test_wide_decode_columns(self):
        for flag, columns in [('0', 3072), ('1', 2816)]:
            self.cell['env_extra']['SPINE_K1_TRIM_DECODE'] = flag
            widths = [f'decode-width blk.0.{op}.weight {columns}'
                      for op in ('ffn_up', 'ffn_gate', 'attn_qkv')] * 47
            self.assertEqual(check_split(self.cell, self.lines + widths, None), (385744896, 282))
            for records in ([], widths[1:], widths + widths[:1],
                            [widths[0].replace(str(columns), '2048')] + widths[1:]):
                with self.assertRaisesRegex(RuntimeError, 'decode_width'):
                    check_split(self.cell, self.lines + records, None)
        self.cell['env_extra']['SPINE_K1_TRIM_DECODE'] = '2'
        with self.assertRaisesRegex(RuntimeError, 'decode_setting'):
            check_split(self.cell, self.lines, None)

    def test_distinct_4b_decode_columns(self):
        cell = self.plan[6]
        lines = self.log(cell)
        for flag, qkv, ffn in [('0', 4096, 4608), ('1', 3840, 4352)]:
            cell['env_extra']['SPINE_K1_TRIM_DECODE'] = flag
            widths = [f'decode-width blk.0.attn_qkv.weight {qkv}',
                      f'decode-width blk.0.ffn_gate.weight {ffn}',
                      f'decode-width blk.0.ffn_up.weight {ffn}'] * 47
            self.assertEqual(check_split(cell, lines + widths, None), (1002700800, 282))
            wrong = [line.replace(str(qkv), str(ffn)) for line in widths]
            with self.assertRaisesRegex(RuntimeError, 'decode_width'):
                check_split(cell, lines + wrong, None)

    def test_warmup_cannot_replace_request_rows(self):
        logs = self.lines.copy()
        logs[logs.index('split-prefill blk.0.ffn_up.weight 32 1152')] = 'split-prefill blk.0.ffn_up.weight 30 1152'
        with self.assertRaisesRegex(RuntimeError, 'missing_prefill_ffn_up'):
            check_split(self.cell, logs, None)
        self.cell.update(kind='chat', prompt_tokens=0)
        with self.assertRaisesRegex(RuntimeError, 'missing_prefill_'):
            check_split(self.cell, [s for s in self.lines if 'weight 32 ' not in s],
                      [dict(prompt_n=256, predicted_n=48)])

    def test_prefill_requires_matrix_rows(self):
        logs = [s for s in self.lines if 'weight 32 ' not in s]
        for op in self.widths:
            logs.extend([f'split-run blk.0.{op}.weight'] * 256)
        with self.assertRaisesRegex(RuntimeError, 'missing_prefill_'):
            check_split(self.cell, logs, None)
        with self.assertRaisesRegex(RuntimeError, 'prefill_shape'):
            check_split(self.cell, self.lines + ['split-prefill blk.0.ffn_up.weight 256 1152'], None)

    def test_inconsistent_runs(self):
        logs = self.lines.copy()
        logs.remove('split-prefill blk.0.ffn_up.weight 32 1152')
        logs.extend(['split-run blk.0.ffn_up.weight'] * 32)
        for bad in (logs, self.lines + ['split-run blk.0.unknown.weight']):
            with self.assertRaisesRegex(RuntimeError, 'split_run_counts'):
                check_split(self.cell, bad, None)

    def test_scope_peak_bounds(self):
        from worker import valid_scope_peak
        limit = 6999998464
        kernel = 1898078208
        sampled = 1898336256
        self.assertTrue(valid_scope_peak(sampled, kernel, limit))
        self.assertTrue(valid_scope_peak(kernel, sampled, limit))
        self.assertFalse(valid_scope_peak(limit + 1, kernel, limit))
        self.assertFalse(valid_scope_peak(sampled, limit + 1, limit))
        self.assertFalse(valid_scope_peak(0, kernel, limit))
        self.assertFalse(valid_scope_peak(sampled, 0, limit))

    def test_split_settings(self):
        from worker import split_settings
        cell = dict(self.cell, split_defaults=True, env_extra={})
        self.assertEqual(split_settings(cell), ('2', 3, '1'))
        cell = dict(self.cell, split_defaults=True, env_extra={'SPINE_K1_SPLIT_FFN': '0'})
        self.assertEqual(split_settings(cell), ('0', 3, '1'))
        cell = dict(self.cell, split_defaults=True, env_extra={'SPINE_K1_NATIVE_POOL': '0'})
        self.assertEqual(split_settings(cell), ('2', 3, '0'))
        cell = dict(self.cell, split_defaults=True,
                    env_extra={'SPINE_K1_SPLIT_FFN': '2', 'SPINE_K1_SPLIT_PREFILL': '0',
                               'SPINE_K1_SPLIT_PACK': '0'})
        self.assertEqual(split_settings(cell), ('2', 0, '0'))
        self.assertEqual(split_settings(self.cell), ('2', 3, '1'))
        self.assertEqual(split_settings(dict(self.cell, env_extra={'SPINE_K1_SPLIT_FFN': '2'})),
                         ('2', 0, '0'))

    def test_missing_width(self):
        logs = [s.replace('weight 32 1152', 'weight 32') for s in self.lines]
        with self.assertRaisesRegex(RuntimeError, 'prefill_record'):
            check_split(self.cell, logs, None)

    def test_decode_before_request(self):
        logs = sorted(self.lines, key=lambda s: not s.startswith('split-run '))
        with self.assertRaisesRegex(RuntimeError, 'missing_split_gate'):
            check_split(self.cell, logs, None)

    def test_turns(self):
        self.cell.update(kind='chat', prompt_tokens=0)
        turns = [dict(prompt_n=256, predicted_n=48), dict(prompt_n=5, predicted_n=3)]
        with self.assertRaisesRegex(RuntimeError, 'split_requests'):
            check_split(self.cell, self.lines, turns)
        logs = self.lines + ['processing task, is_child = 0']
        with self.assertRaisesRegex(RuntimeError, 'missing_split_gate'):
            check_split(self.cell, logs, turns)
        for op, cols in self.widths.items():
            logs.append(f'split-prefill blk.0.{op}.weight 4 {cols}')
            logs.extend([f'split-run blk.0.{op}.weight'] * 3)
        self.assertEqual(check_split(self.cell, logs, turns), (385744896, 300))

    def test_unexpected_paths(self):
        with self.assertRaisesRegex(RuntimeError, 'unexpected_split'):
            check_split(self.plan[0], self.lines, None)
        with self.assertRaisesRegex(RuntimeError, 'unexpected_parallel_pack'):
            check_split(self.plan[2], self.lines, None)
        self.cell['env_extra']['SPINE_K1_SPLIT_PREFILL'] = '0'
        with self.assertRaisesRegex(RuntimeError, 'prefill_shape'):
            check_split(self.cell, self.lines, None)


class PlanTests(unittest.TestCase):
    def setUp(self):
        from confirm import make_plan
        from audit import check_prefill_plan

        self.check = check_prefill_plan
        self.batch = make_plan(json.loads((RAW / 'plan.json').read_text())['cells'], 'test')
        self.plan = self.batch['cells']

    def test_plan(self):
        self.check(self.plan)
        self.assertEqual(self.batch['retry_count'], 0)
        self.assertEqual(len(self.plan), 14)
        self.assertEqual(sum(c['prompt_tokens'] for c in self.plan), 3072)
        self.assertEqual(sum(c['n_predict'] for c in self.plan if c['kind'] != 'chat'), 576)

    def test_matrix(self):
        with self.assertRaisesRegex(ValueError, 'matrix'):
            self.check(self.plan[:-1])

    def test_duplicate_cells(self):
        self.plan[3]['cell_id'] = self.plan[2]['cell_id']
        with self.assertRaisesRegex(ValueError, 'cell_ids'):
            self.check(self.plan)

    def test_split_settings(self):
        self.plan[2]['env_extra']['SPINE_K1_SPLIT_PREFILL'] = '0'
        with self.assertRaisesRegex(ValueError, 'split_settings'):
            self.check(self.plan)

    def test_answers(self):
        self.plan[-1]['turns'][0][1] = '41'
        with self.assertRaisesRegex(ValueError, 'answers'):
            self.check(self.plan)

    def test_request_size(self):
        self.plan[0]['prompt_tokens'] = 128
        with self.assertRaisesRegex(ValueError, 'request_size'):
            self.check(self.plan)

    def test_batch_totals(self):
        from audit import check_batch
        counts = dict(passed=14, failed=0, incomplete=0, blocked=0, unattempted=0)
        summary = dict(planned=14, gate_passed=True, counts=counts)
        check_batch(self.batch, summary)
        with self.assertRaisesRegex(ValueError, 'batch'):
            check_batch(dict(self.batch, retry_count=1), summary)
        counts['failed'] = 1
        with self.assertRaisesRegex(ValueError, 'batch'):
            check_batch(self.batch, summary)

    def test_configuration(self):
        self.plan[2]['threads'] = 4
        with self.assertRaisesRegex(ValueError, 'configuration'):
            self.check(self.plan)

    def test_launch(self):
        from audit import check_launch
        launch = json.loads((RAW / 'attempts/01-2B-base/launch.json').read_text())
        check_launch(self.plan[0], launch)
        launch['argv'][2] = self.plan[-1]['model_path']
        with self.assertRaisesRegex(ValueError, 'launch'):
            check_launch(self.plan[0], launch)

    def test_lifetime(self):
        from audit import check_lifetime
        rows = [dict(time=10), dict(time=36)]
        metrics = dict(server_lifetime_ms=26200, client_total_ms=18000)
        check_lifetime(metrics, rows, self.plan[0])
        check_lifetime(dict(metrics, server_lifetime_ms=300500), [rows[0], dict(time=309.5)], self.plan[0])
        for value in (25999, 7100000):
            with self.assertRaisesRegex(ValueError, 'lifetime'):
                check_lifetime(dict(metrics, server_lifetime_ms=value), rows, self.plan[0])
        with self.assertRaisesRegex(ValueError, 'end_to_end'):
            check_lifetime(dict(metrics, client_total_ms=27000), rows, self.plan[0])


class DefaultPlanTests(unittest.TestCase):
    def setUp(self):
        from confirm_defaults import make_long_plan, make_short_plan
        from audit import check_default_long_plan, check_default_short_plan

        templates = json.loads((RAW / 'plan.json').read_text())['cells']
        self.short = make_short_plan(templates, 'test')
        self.long = make_long_plan(templates, 'test')
        self.check_short = check_default_short_plan
        self.check_long = check_default_long_plan

    def test_short_plan(self):
        self.check_short(self.short['cells'])
        self.assertEqual(len(self.short['cells']), 10)
        self.assertEqual(self.short['retry_count'], 0)
        self.assertEqual(self.short['cells'][0]['env_extra'], {'SPINE_K1_SPLIT_FFN': '0'})
        self.assertEqual(self.short['cells'][1]['env_extra'], {})
        self.assertEqual(self.short['cells'][4]['turns'][1][1], '482917')

    def test_long_plan(self):
        self.check_long(self.long['cells'])
        self.assertEqual([(c['model'], c['prompt_tokens'], c['context']) for c in self.long['cells']],
                         [('2B', 16384, 20480), ('4B', 16384, 20480),
                          ('2B', 32768, 36864), ('4B', 32768, 36864)])
        self.assertTrue(all(c['env_extra'] == {} for c in self.long['cells']))

    def test_short_plan_faults(self):
        plan = copy.deepcopy(self.short['cells'])
        plan[1]['env_extra'] = {'SPINE_K1_SPLIT_FFN': '0'}
        with self.assertRaisesRegex(ValueError, 'split_settings'):
            self.check_short(plan)
        plan = copy.deepcopy(self.short['cells'])
        plan[2]['split_defaults'] = False
        with self.assertRaisesRegex(ValueError, 'configuration'):
            self.check_short(plan)
        plan = copy.deepcopy(self.short['cells'])
        plan[-1]['turns'][1][1] = '000000'
        with self.assertRaisesRegex(ValueError, 'answers'):
            self.check_short(plan)

    def test_long_plan_faults(self):
        plan = copy.deepcopy(self.long['cells'])
        plan[3]['deadline_s'] = 3600
        with self.assertRaisesRegex(ValueError, 'matrix'):
            self.check_long(plan)
        plan = copy.deepcopy(self.long['cells'])
        plan[3]['env_extra'] = {'SPINE_K1_SPLIT_PREFILL': '3'}
        with self.assertRaisesRegex(ValueError, 'configuration'):
            self.check_long(plan)
