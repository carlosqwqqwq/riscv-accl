"""Check the K1 draft counts with hand counts and board logs."""
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'finals-candidates'))
from worker import MICROBATCH, check_split, mtp_flags, mtp_rows, request

RUN = HERE.parents[1] / 'reports/raw/k1-mtp-20261222-r54/measure'


class MtpTests(unittest.TestCase):
    def setUp(self):
        self.cell = json.loads((RUN / 'plan.json').read_text())['cells'][1]
        folder = RUN / 'attempts' / self.cell['cell_id']
        self.lines = (folder / 'server.log').read_text().splitlines()
        self.metrics = json.loads((folder / 'response.json').read_text())['quality']['turns'][0]['metrics']
        self.stream = (folder / '0/output.sse').read_bytes()
        self.tokens = json.loads((folder / '0/request.json').read_text())['prompt']

    def read_response(self, stream, prompt):
        with TemporaryDirectory() as tmp, patch('worker.base.post_json', return_value={'tokens': prompt}), \
                patch('worker.urllib.request.urlopen', return_value=BytesIO(stream)):
            return request(self.cell, 'http://localhost', Path(tmp), self.cell['turns'][0][0])

    def test_stream_counts(self):
        reply, metrics, _, _ = self.read_response(self.stream, self.tokens)
        self.assertEqual(reply, self.cell['turns'][0][1])
        self.assertEqual((metrics['prompt_n'], metrics['predicted_n']), (45, 24))
        with self.assertRaisesRegex(RuntimeError, 'chat_stream_gap'):
            self.read_response(self.stream.split(b'\n', 1)[1], self.tokens)
        with self.assertRaisesRegex(RuntimeError, 'chat_token_count'):
            self.read_response(self.stream, self.tokens[1:])

    def test_utf8_fragments(self):
        events = [
            dict(stop=False, tokens_predicted=2, tokens=[91], content='图'),
            dict(stop=False, tokens_predicted=3, tokens=[248046], content=''),
            dict(stop=True, truncated=False, stop_type='eos', content='',
                 timings=dict(prompt_n=1, predicted_n=3))]
        stream = ''.join('data: ' + json.dumps(event) + '\n' for event in events).encode()
        reply, metrics, _, _ = self.read_response(stream, [9])
        self.assertEqual((reply, metrics['predicted_n']), ('图', 3))
        with self.assertRaisesRegex(RuntimeError, 'chat_token_count'):
            self.read_response(stream.replace(b'"predicted_n": 3', b'"predicted_n": 4'), [9])

    def test_launch(self):
        self.assertEqual(mtp_flags(self.cell), ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3',
                                               '--spec-draft-p-min', '0.0'])
        self.assertEqual(mtp_flags({}), [])
        for bad in [dict(mtp_max=n) for n in [0, True, MICROBATCH]] + [
                dict(kind='timing_recall'), dict(env_extra={'LLAMA_TRACE': '1'}),
                dict(env_extra={'SPINE_SPEC_RS': '1'})]:
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, 'mtp_settings'):
                mtp_flags(dict(self.cell, **bad))

    def test_checkpoint(self):
        self.assertEqual(check_split(self.cell, self.lines, [self.metrics]), (96436224, 0))
        # Six drafts. Five replays each add one correction to the server count.
        self.assertEqual(self.metrics['draft_n_accepted'], 17)
        self.assertEqual(self.metrics['first_accepted'], 12)
        self.assertEqual(self.metrics['replay_batches'], 5)
        self.assertEqual(self.metrics['target_batches'], 11)
        self.assertEqual(self.metrics['target_rows'], 43)

    def test_snapshots(self):
        events = ['accepted  0/ 3 draft tokens', 'accepted  2/ 3 draft tokens']
        metrics = dict(draft_n=6, draft_n_accepted=2, predicted_n=5)
        self.assertEqual(mtp_rows(events, metrics, 3, True), [4, 4])
        self.assertEqual(metrics['first_accepted'], 2)
        self.assertEqual(metrics['replay_batches'], 0)
        self.assertEqual(metrics['target_rows'], 8)
        self.assertEqual(mtp_rows(events, dict(metrics, predicted_n=7), 3, True), [4, 4, 1, 1])
        with self.assertRaisesRegex(RuntimeError, 'mtp_output'):
            mtp_rows(events, dict(metrics, predicted_n=2), 3, True)

    def test_trace_errors(self):
        for old, new, error in [
                ('1/ 3 draft tokens', '4/ 3 draft tokens', 'mtp_event'),
                ('1/ 3 draft tokens', '1/ 4 draft tokens', 'mtp_event'),
                ('2/ 2 draft tokens', '1/ 1 draft tokens', 'mtp_replay'),
                (' (restore checkpoint)', '', 'mtp_event')]:
            with self.subTest(new=new), self.assertRaisesRegex(RuntimeError, error):
                mtp_rows([s.replace(old, new) for s in self.lines], self.metrics, 3, False)
        for key in ('draft_n', 'draft_n_accepted'):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'mtp_totals'):
                mtp_rows(self.lines, dict(self.metrics, **{key: 1}), 3, False)
        with self.assertRaisesRegex(RuntimeError, 'mtp_totals'):
            mtp_rows(['accepted 1/3 draft tokens (restore checkpoint)'],
                     dict(draft_n=3, draft_n_accepted=0), 3, False)
        with self.assertRaisesRegex(RuntimeError, 'mtp_server_error'):
            mtp_rows(['0.02.100.000 E spec        draft: llama_decode[3] returned -1', *self.lines],
                     self.metrics, 4, False)

    def test_paths(self):
        for old, new, error in [
                ('ffn_up.weight 3 2304', 'ffn_up.weight 4 2304', 'mtp_projection'),
                ('ffn_up.weight 9 2304', 'ffn_up.weight 8 2304', 'mtp_projection'),
                ('split-head ', 'missing ', 'output_head')]:
            with self.subTest(old=old), self.assertRaisesRegex(RuntimeError, error):
                check_split(self.cell, [s.replace(old, new) for s in self.lines], [self.metrics])
        changed = [s.replace('ffn_up.weight 9 ', 'ffn_up.weight 10 ').replace(
            'ffn_up.weight 32 ', 'ffn_up.weight 31 ') for s in self.lines]
        with self.assertRaisesRegex(RuntimeError, 'mtp_projection'):
            check_split(self.cell, changed, [self.metrics])
        self.cell['env_extra']['SPINE_K1_SPLIT_FFN'] = '0'
        with self.assertRaisesRegex(RuntimeError, 'mtp_requires_split'):
            check_split(self.cell, [], [self.metrics])
