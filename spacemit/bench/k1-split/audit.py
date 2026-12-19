"""Check the raw records before you use a pair."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import Counter
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'spacemit/bench/finals-candidates'))
from board_worker import ACCESS_CODE
from worker import MICROBATCH, SHUTDOWN_S, BUDGET, CAP, RESERVE, MODELS, Q4_0_ELEMENTS, Q4_0_BYTES, check_split, valid_scope_peak
from confirm_defaults import CHAT_ANSWERS, LONG_SHAPES, PAIR_ARMS, SHORT_ARMS, SHORT_PAIRS

PATCH_FILE = HERE.parents[2] / 'spacemit/experiments/2026-12-19-dual-cluster-split.patch'
PREFILL_PATCH = PATCH_FILE.with_name('2026-12-19-k1-prefill.patch')
DEFAULTS_PATCH = PATCH_FILE.with_name('2026-12-19-k1-prefill-defaults.patch')
PREFILL_ARMS = ('base', 'decode', 'split')
FAULT_REASONS = {
    'crash': lambda reason: isinstance(reason, str) and reason.startswith('worker_crash_exit_'),
    'timeout': lambda reason: reason == 'controller_timeout',
    'truncation': lambda reason: isinstance(reason, str) and reason.startswith('output_truncated:'),
    'bad_quality': lambda reason: reason == 'quality_failure_recall',
    'pass': lambda reason: reason is None,
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(file):
    return json.loads(file.read_text())


def check_memory(record, rows):
    limit = record['scope_limit']
    require(0 < limit <= CAP and record['swap_limit'] == 0, 'scope')
    require(0 < record['idle'] <= RESERVE, 'idle')
    sampled = max(int(s['scope_B']) for s in rows)
    kernel = record.get('scope_kernel_peak', record['scope_peak'])
    if 'scope_kernel_peak' in record:
        require(record['scope_sample_peak'] == sampled, 'scope_sample_peak')
        require(record['scope_peak'] == max(sampled, kernel), 'scope_peak')
    require(valid_scope_peak(sampled, kernel, limit), 'scope_peak')
    require(0 < max(int(s['used_B']) for s in rows) == record['used_peak'] < BUDGET, 'board')
    require(0 < max(int(s['hwm_KiB']) for s in rows) * 1024 == record['hwm'], 'hwm')


def check_weights(cell, lines, allocated):
    layers, hidden, intermediate, *_ = MODELS[cell['model']]
    size = hidden * intermediate // Q4_0_ELEMENTS * Q4_0_BYTES // 2
    expected = Counter()
    if cell['arm'] == 'split':
        for layer in range(layers):
            for op in ('up', 'gate', 'down'):
                expected[f'split-pack blk.{layer}.ffn_{op}.weight {size}'] += 1
    require(Counter(s for s in lines if s.startswith('split-pack ')) == expected, 'pack')
    require(allocated == size * sum(expected.values()), 'packed_bytes')
    runs = [s for s in lines if s.startswith('split-run ')]
    if cell['arm'] == 'split':
        minimum = cell['n_predict'] - 1 if cell['kind'] == 'timing_recall' else 1
        for op in ('gate', 'down', 'up'):
            require(runs.count(f'split-run blk.0.ffn_{op}.weight') >= minimum, f'split_run_{op}')
    else:
        require(not runs, 'unexpected_split_run')


def check_injection(injection_root):
    plan = read(injection_root / 'plan.json')['cells']
    modes = {cell['cell_id']: cell['fault_mode'] for cell in plan}
    summary = read(injection_root / 'summary.json')
    require(summary['planned'] == 5 and not summary['gate_passed'], 'injection_gate')
    records = summary['records']
    require([r['status'] for r in records] == ['failed'] * 4 + ['passed'], 'injection_records')
    require(all(FAULT_REASONS[modes[r['cell_id']]](r['failure_reason']) for r in records), 'injection_reason')


def check_stream(events, expected):
    last = events[-1]
    require(last['stop'] and not last['truncated'], 'stream')
    answer = ''.join(e['content'] for e in events).strip()
    if expected is not None:
        require(last['stop_type'] == 'eos' and answer == expected, 'chat')
    else:
        require(last['stop_type'] == 'limit' and answer.splitlines()[:1] == [ACCESS_CODE], 'recall')


def check_request(cell, request, timing_only):
    require(request['seed'] == 42 and request['temperature'] == 0.0 and
            request['n_predict'] == cell['n_predict'] and request['stream'] is True and
            request['ignore_eos'] is timing_only and request['cache_prompt'] is False and
            request['return_tokens'] is True, f"{cell['cell_id']}_request")


def check_speed(last, cell, metrics, ids):
    timing = last['timings']
    require(len(ids) == cell['n_predict'], 'output_length')
    for phase, target in [('prompt', cell['prompt_tokens']), ('predicted', cell['n_predict'])]:
        require(timing[phase + '_n'] == metrics[phase + '_n'] == target, 'length')
        ms = timing[phase + '_ms']
        require(math.isfinite(ms) and ms > 0, 'duration')
        require(math.isclose(target * 1000 / ms, metrics[phase + '_per_second']), 'rate')
    require(0 < metrics['client_ttft_ms'] <= metrics['client_total_ms'] < math.inf, 'client')


def check_prefill_plan(plan):
    order = PREFILL_ARMS + PREFILL_ARMS[::-1] + ('chat',)
    expected = [(model, arm) for model in MODELS for arm in order]
    require([(c['model'], 'chat' if c['kind'] == 'chat' else c['arm']) for c in plan] == expected, 'matrix')
    require(len({c['cell_id'] for c in plan}) == len(plan), 'cell_ids')
    for cell in plan:
        require(cell['threads'] == 8 and cell['kv_type'] == 'f16' and cell['context'] == 12288 and
                cell['deadline_s'] == 300 and cell['model_path'].endswith(
                    f"/Qwen3.5-{cell['model']}-MTP-Q4_0-embQ4_0-dv64k.gguf"), 'configuration')
        arm = cell['arm']
        env = dict(SPINE_K1_SPLIT_FFN='0' if arm == 'base' else '2')
        if arm == 'split':
            env.update(SPINE_K1_SPLIT_PACK='1', SPINE_K1_SPLIT_PREFILL='3')
        require(cell['env_extra'] == env, 'split_settings')
        if cell['kind'] == 'chat':
            require(arm == 'split' and [t[1] for t in cell['turns']] == ['42', '482917'], 'answers')
        else:
            require((cell['prompt_tokens'], cell['n_predict']) == (256, 48), 'request_size')


def check_default_short_plan(plan):
    expected = [(model, arm) for model in MODELS for arm in SHORT_ARMS]
    require([(c['model'], 'chat' if c['kind'] == 'chat' else c['arm']) for c in plan] == expected, 'matrix')
    require(len({c['cell_id'] for c in plan}) == len(plan), 'cell_ids')
    for cell in plan:
        require(cell['threads'] == 8 and cell['kv_type'] == 'f16' and cell['context'] == 12288 and
                cell['deadline_s'] == 300 and cell['split_defaults'] is True and
                cell['model_path'].endswith(
                    f"/Qwen3.5-{cell['model']}-MTP-Q4_0-embQ4_0-dv64k.gguf"), 'configuration')
        if cell['kind'] == 'chat':
            require(cell['arm'] == 'default' and cell['env_extra'] == {} and
                    tuple(t[1] for t in cell['turns']) == CHAT_ANSWERS, 'answers')
        else:
            env = {} if cell['arm'] == 'default' else {'SPINE_K1_SPLIT_FFN': '0'}
            require(cell['env_extra'] == env, 'split_settings')
            require((cell['prompt_tokens'], cell['n_predict']) == (256, 48), 'request_size')


def check_default_long_plan(plan):
    require([(c['model'], c['prompt_tokens'], c['context'], c['deadline_s']) for c in plan] ==
            list(LONG_SHAPES), 'matrix')
    require(len({c['cell_id'] for c in plan}) == len(plan), 'cell_ids')
    for cell in plan:
        require(cell['threads'] == 8 and cell['kv_type'] == 'f16' and cell['n_predict'] == 64 and
                cell['kind'] == 'timing_recall' and cell['arm'] == 'default' and
                cell['split_defaults'] is True and cell['env_extra'] == {} and
                cell['model_path'].endswith(
                    f"/Qwen3.5-{cell['model']}-MTP-Q4_0-embQ4_0-dv64k.gguf"), 'configuration')


def check_launch(cell, launch):
    argv = launch['argv']
    require(launch['extra'] == cell['env_extra'] and argv[1:] == [
        '-m', cell['model_path'], '--alias', 'local', '--host', '127.0.0.1', '--port', str(cell['port']),
        '-c', str(cell['context']), '-ngl', '0', '-np', '1', '-fa', 'on', '-b', '64', '-ub', str(MICROBATCH),
        '-t', str(cell['threads']), '-tb', str(cell['threads']), '-ctk', cell['kv_type'], '-ctv', cell['kv_type']
    ], 'launch')


def check_lifetime(metrics, rows, cell):
    lifetime = metrics['server_lifetime_ms']
    span = 1000 * (float(rows[-1]['time']) - float(rows[0]['time']))
    require(0 < span <= lifetime <= (cell['deadline_s'] + SHUTDOWN_S) * 1000, 'lifetime')
    if cell['kind'] != 'chat':
        require(metrics['client_total_ms'] <= lifetime, 'end_to_end')


def check_batch(batch, summary):
    plan = batch['cells']
    counts = dict(passed=len(plan), failed=0, incomplete=0, blocked=0, unattempted=0)
    require(batch['retry_count'] == 0 and summary['gate_passed'] and
            len(plan) == summary['planned'] and summary['counts'] == counts, 'batch')


def audit(root, prefill=False):
    batch = read(root / 'plan.json')
    check_batch(batch, read(root / 'summary.json'))
    plan = batch['cells']
    receipt_file = root.parent / 'build-receipt.json'
    require(receipt_file.exists(), 'receipt')
    receipt = read(receipt_file)
    patch = PREFILL_PATCH if prefill else PATCH_FILE
    require(hashlib.sha256(patch.read_bytes()).hexdigest() == receipt['patch_sha256'], 'patch_sha256')
    if prefill:
        check_prefill_plan(plan)
    injection_dir = root.parent / 'injection'
    require((injection_dir / 'summary.json').exists(), 'injection')
    check_injection(injection_dir)
    groups = {}
    for cell in plan:
        name = cell['cell_id']
        folder = root / 'attempts' / name
        result = read(folder / 'attempt_result.json')
        require(result['status'] == 'passed' and result['client_exit'] == 0, name)
        require(result['failure_reason'] is None and result['server_exit'] in (0, -15), f'{name}_server')
        require(result['library'].endswith('/build/bin/libggml-cpu.so.0.16.0'), f'{name}_library')
        require(receipt['libggml_cpu_sha256'] == cell['expected_cpu_sha256'], f'{name}_sha256')
        memory = result['memory']
        with (folder / 'memory.csv').open() as f:
            rows = list(csv.DictReader(f))
        check_memory(memory, rows)
        lines = (folder / 'server.log').read_text().splitlines()
        turns = []
        if prefill:
            check_launch(cell, read(folder / 'launch.json'))
            check_lifetime(result['metrics'], rows, cell)
        else:
            check_weights(cell, lines, memory['packed'])
        for path, expected in ([(folder / str(i), turn[1]) for i, turn in enumerate(cell['turns'])]
                               if cell['kind'] == 'chat' else [(folder, None)]):
            request = read(path / 'request.json')
            check_request(cell, request, expected is None)
            events = [json.loads(s[5:]) for s in (path / 'output.sse').read_text().splitlines() if s.startswith('data:')]
            check_stream(events, expected)
            ids = [token for e in events for token in e['tokens']]
            timing = events[-1]['timings']
            if prefill:
                require(len(request['prompt']) == timing['prompt_n'] > 0 and
                        len(ids) == timing['predicted_n'] > 0, 'stream_counts')
                if expected is not None:
                    turns.append(timing)
            if expected is None:
                metrics = result['metrics']
                check_speed(events[-1], cell, metrics, ids)
                if prefill:
                    require(metrics['client_ttft_ms'] >= timing['prompt_ms'] and
                            metrics['client_total_ms'] >= timing['prompt_ms'] + timing['predicted_ms'], 'clock')
                groups.setdefault(cell['model'], []).append((cell['arm'], request, ids, metrics))
        if prefill:
            require(turns == [t['metrics'] for t in result['quality'].get('turns', [])], 'turns')
            packed, calls = check_split(cell, lines, turns)
            require((packed, calls) == (memory['packed'], result['split_calls_layer0']), 'split_counts')
        print(name, memory['idle'] + memory['hwm'], memory['used_peak'], memory['scope_peak'])
    arms = PREFILL_ARMS if prefill else ('base', 'split')
    fields = ['prompt_per_second', 'client_ttft_ms', 'predicted_per_second', 'client_total_ms']
    if prefill:
        fields.append('server_lifetime_ms')
    for model, samples in groups.items():
        require(tuple(s[0] for s in samples) == arms + arms[::-1], 'pairs')
        require(all(s[1] == samples[0][1] for s in samples), 'requests')
        require(all(s[2] == samples[0][2] for s in samples), 'tokens')
        print(model, 'identical token lists', True)
        for field in fields:
            values = [mean(s[3][field] for s in samples if s[0] == arm) for arm in arms]
            print(field, *values, 100 * (values[-1] / values[0] - 1))


def audit_defaults(root, kind):
    """Check a default-on short or long batch against the raw records."""
    batch = read(root / 'plan.json')
    check_batch(batch, read(root / 'summary.json'))
    plan = batch['cells']
    if kind == 'short':
        check_default_short_plan(plan)
    else:
        check_default_long_plan(plan)
    receipt_file = root.parent / 'build-receipt.json'
    require(receipt_file.exists(), 'receipt')
    receipt = read(receipt_file)
    require(hashlib.sha256(DEFAULTS_PATCH.read_bytes()).hexdigest() == receipt['patch_sha256'], 'patch_sha256')
    injection_dir = root.parent / 'injection'
    require((injection_dir / 'summary.json').exists(), 'injection')
    check_injection(injection_dir)
    groups = {}
    for cell in plan:
        name = cell['cell_id']
        folder = root / 'attempts' / name
        result = read(folder / 'attempt_result.json')
        require(result['status'] == 'passed' and result['client_exit'] == 0, name)
        require(result['failure_reason'] is None and result['server_exit'] in (0, -15), f'{name}_server')
        require(result['library'].endswith('/build/bin/libggml-cpu.so.0.16.0'), f'{name}_library')
        require(receipt['libggml_cpu_sha256'] == cell['expected_cpu_sha256'], f'{name}_sha256')
        memory = result['memory']
        with (folder / 'memory.csv').open() as f:
            rows = list(csv.DictReader(f))
        check_memory(memory, rows)
        lines = (folder / 'server.log').read_text().splitlines()
        turns = []
        check_launch(cell, read(folder / 'launch.json'))
        check_lifetime(result['metrics'], rows, cell)
        for path, expected in ([(folder / str(i), turn[1]) for i, turn in enumerate(cell['turns'])]
                               if cell['kind'] == 'chat' else [(folder, None)]):
            request = read(path / 'request.json')
            check_request(cell, request, expected is None)
            events = [json.loads(s[5:]) for s in (path / 'output.sse').read_text().splitlines() if s.startswith('data:')]
            check_stream(events, expected)
            ids = [token for e in events for token in e['tokens']]
            timing = events[-1]['timings']
            require(len(request['prompt']) == timing['prompt_n'] > 0 and
                    len(ids) == timing['predicted_n'] > 0, 'stream_counts')
            if expected is not None:
                turns.append(timing)
            else:
                metrics = result['metrics']
                check_speed(events[-1], cell, metrics, ids)
                require(metrics['client_ttft_ms'] >= timing['prompt_ms'] and
                        metrics['client_total_ms'] >= timing['prompt_ms'] + timing['predicted_ms'], 'clock')
                if kind == 'short':
                    groups.setdefault(cell['model'], []).append((cell['arm'], request, ids, metrics))
        require(turns == [t['metrics'] for t in result['quality'].get('turns', [])], 'turns')
        packed, calls = check_split(cell, lines, turns)
        require((packed, calls) == (memory['packed'], result['split_calls_layer0']), 'split_counts')
        print(name, memory['idle'] + memory['hwm'], memory['used_peak'], memory['scope_peak'])
    if kind == 'short':
        fields = ['prompt_per_second', 'client_ttft_ms', 'predicted_per_second', 'client_total_ms',
                  'server_lifetime_ms']
        for model, samples in groups.items():
            require(tuple(s[0] for s in samples) == SHORT_PAIRS, 'pairs')
            require(all(s[1] == samples[0][1] for s in samples), 'requests')
            require(all(s[2] == samples[0][2] for s in samples), 'tokens')
            print(model, 'identical token lists', True)
            for field in fields:
                a, b = [mean(s[3][field] for s in samples if s[0] == arm) for arm in PAIR_ARMS]
                print(field, a, b, 100 * (b / a - 1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--prefill', action='store_true')
    parser.add_argument('--defaults', choices=('short', 'long'))
    args = parser.parse_args()
    if args.prefill and args.defaults:
        parser.error('--prefill and --defaults are exclusive')
    if args.defaults:
        audit_defaults(args.root, args.defaults)
    else:
        audit(args.root, args.prefill)
