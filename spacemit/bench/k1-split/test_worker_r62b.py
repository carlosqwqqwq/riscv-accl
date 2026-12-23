"""Unit tests for worker_r62b MTP p_min flags and early-stop EOS checks."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'finals-candidates'))
sys.path.insert(0, str(HERE))
import worker_r62b as w  # noqa: E402


class WorkerR62bMtpTests(unittest.TestCase):
    def _cell(self, **extra):
        cell = {
            'kind': 'chat',
            'model': '4B',
            'threads': 8,
            'mtp_max': 3,
            'split_defaults': True,
            'compact_defaults': True,
            'env_extra': {
                'SPINE_SPEC_RS': '1',
                'LLAMA_TRACE': '1',
                'SPINE_K1_SPLIT_FFN': '2',
                'SPINE_K1_SPLIT_PREFILL': '6',
                'SPINE_K1_SPLIT_DECODE': '8',
                'SPINE_K1_SPLIT_VERIFY': '8',
                'SPINE_K1_SPLIT_PACK': '1',
                'SPINE_K1_SPLIT_MTP': '1',
            },
        }
        cell.update(extra)
        return cell

    def test_mtp_flags_p_min(self):
        self.assertEqual(
            w.mtp_flags(self._cell()),
            ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0'],
        )
        self.assertEqual(
            w.mtp_flags(self._cell(mtp_p_min=0.5)),
            ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.5'],
        )
        for bad in (-0.1, 1.5, True, '0.5'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RuntimeError, 'mtp_settings'):
                    w.mtp_flags(self._cell(mtp_p_min=bad))

    def test_split_default_values(self):
        cell = {'split_defaults': True, 'env_extra': {}}
        mode, prefill, decode, head_decode, verify, pack, split_mtp = w.split_settings(cell)
        self.assertEqual((mode, prefill, decode, verify), ('2', 6, 8, 8))
        self.assertEqual(split_mtp, '1')
        cell_2b = {'split_defaults': True, 'model': '2B', 'env_extra': {}}
        mode, prefill, decode, head_decode, verify, pack, split_mtp = w.split_settings(cell_2b)
        self.assertEqual((mode, prefill, decode, head_decode, verify), ('2', 6, 9, 9, 8))
        cell_4b = {'split_defaults': True, 'model': '4B', 'env_extra': {}}
        self.assertEqual(w.split_settings(cell_4b)[2], 8)
        override = {'split_defaults': True, 'model': '2B', 'env_extra': {'SPINE_K1_SPLIT_DECODE': '8'}}
        self.assertEqual(w.split_settings(override)[2], 8)

    def test_mtp_rows_early_stop_empty_and_multi(self):
        metrics = {'draft_n': 0, 'draft_n_accepted': 0, 'predicted_n': 5}
        with self.assertRaisesRegex(RuntimeError, 'mtp_totals'):
            w.mtp_rows([], dict(metrics), 3, True, allow_early_stop=False)
        rows = w.mtp_rows([], metrics, 3, True, allow_early_stop=True)
        self.assertEqual(rows, [])
        self.assertEqual(metrics['mtp_emitted'], 0)
        with self.assertRaisesRegex(RuntimeError, 'mtp_totals'):
            w.mtp_rows([], {'predicted_n': 5}, 3, True, allow_early_stop=True)

        lines = [
            'accepted 2/3 draft tokens',
            'accepted 1/1 draft tokens',
        ]
        m2 = {'draft_n': 4, 'draft_n_accepted': 3, 'predicted_n': 8}
        rows2 = w.mtp_rows(lines, m2, 3, True, allow_early_stop=True)
        self.assertEqual(rows2, [4, 2])
        self.assertEqual(m2['first_accepted'], 3)
        self.assertEqual(m2['mtp_emitted'], 5)
        self.assertEqual(m2['mtp_last_accepted'], 1)

    def test_check_split_early_stop_eos_overshoot(self):
        cell = self._cell(mtp_p_min=0.7)
        expected, widths = w.split_layout(cell)
        base_lines = [f'split-pack {name} {size}' for name, size in expected.items()]
        base_lines += [f'split-pack-threads blk.0.{op}.weight 8' for op in widths]

        def build_log(tail, events):
            lines = list(base_lines)
            lines.append('processing task,')
            for op, n in widths.items():
                cols = w._share_cols(n, 6)
                lines.append(f'split-prefill blk.0.{op}.weight 32 {cols}')
                lines.append(f'split-prefill blk.0.{op}.weight 32 {cols}')
                cols_v = w._share_cols(n, 8)
                lines.append(f'split-prefill blk.0.{op}.weight 4 {cols_v}')
                for r in tail:
                    if r == 1:
                        lines.append(f'split-run blk.0.{op}.weight')
                    else:
                        lines.append(f'split-prefill blk.0.{op}.weight {r} {cols_v}')
            for ev in events:
                lines.append(ev)
            lines += ['split-head token_embd.weight 124160'] * (1 + len(tail))
            return lines

        # 1 interleaved direct step + 5 accepted 3/3 batches (emitted=20, last_accepted=3, decoded=19 -> overshoot=2 <= 3)
        events = ['accepted  3/ 3 draft tokens'] * 5
        turns = [{'prompt_n': 68, 'predicted_n': 20, 'draft_n': 15, 'draft_n_accepted': 15}]
        _, calls = w.check_split(cell, build_log([1, 4, 4, 4, 4, 4], events), turns)
        self.assertEqual(turns[0]['target_batches'], 6)
        self.assertEqual(calls, len(widths))

        # Overshoot > last_accepted must fail (n_direct=3 -> overshoot=4 > 3)
        with self.assertRaisesRegex(RuntimeError, 'mtp_projection'):
            w.check_split(cell, build_log([1, 1, 1, 4, 4, 4, 4, 4], events), [dict(turns[0])])

        # Wrong verify-batch order must fail
        ev_mixed = ['accepted  2/ 2 draft tokens', 'accepted  3/ 3 draft tokens']
        t_mixed = [{'prompt_n': 68, 'predicted_n': 9, 'draft_n': 5, 'draft_n_accepted': 5}]
        with self.assertRaisesRegex(RuntimeError, 'mtp_projection'):
            w.check_split(cell, build_log([1, 4, 3], ev_mixed), t_mixed)


if __name__ == '__main__':
    unittest.main()
