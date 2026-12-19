"""Check the raw records before you use a pair."""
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
from worker import BUDGET, CAP, RESERVE

# Expected geometry of the two test models from the GGUF metadata.
# Keep this table as the independent audit reference. Do not read it from the patch.
MODELS = {'2B': (24, 2048, 6144), '4B': (32, 2560, 9216)}
Q4_0_ELEMENTS = 32
Q4_0_BYTES = 18
PATCH_FILE = HERE.parents[2] / 'spacemit/experiments/2026-12-19-dual-cluster-split.patch'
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
    require(0 < max(int(s['scope_B']) for s in rows) <= record['scope_peak'] <= limit, 'scope_peak')
    require(0 < max(int(s['used_B']) for s in rows) == record['used_peak'] < BUDGET, 'board')
    require(0 < max(int(s['hwm_KiB']) for s in rows) * 1024 == record['hwm'] <= CAP, 'hwm')


def check_weights(cell, lines, allocated):
    layers, hidden, intermediate = MODELS[cell['model']]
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


def audit(root):
    plan = read(root / 'plan.json')['cells']
    summary = read(root / 'summary.json')
    require(summary['gate_passed'] and len(plan) == summary['planned'] == summary['counts']['passed'], 'batch')
    receipt_file = root.parent / 'build-receipt.json'
    require(receipt_file.exists(), 'receipt')
    receipt = read(receipt_file)
    require(hashlib.sha256(PATCH_FILE.read_bytes()).hexdigest() == receipt['patch_sha256'], 'patch_sha256')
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
            check_memory(memory, list(csv.DictReader(f)))
        lines = (folder / 'server.log').read_text().splitlines()
        check_weights(cell, lines, memory['packed'])
        for path, expected in ([(folder / str(i), turn[1]) for i, turn in enumerate(cell['turns'])]
                               if cell['kind'] == 'chat' else [(folder, None)]):
            request = read(path / 'request.json')
            check_request(cell, request, expected is None)
            events = [json.loads(s[5:]) for s in (path / 'output.sse').read_text().splitlines() if s.startswith('data:')]
            check_stream(events, expected)
            if expected is None:
                ids = [token for e in events for token in e['tokens']]
                metrics = result['metrics']
                check_speed(events[-1], cell, metrics, ids)
                groups.setdefault(cell['model'], []).append((cell['arm'], request, ids, metrics))
        print(name, memory['idle'] + memory['hwm'], memory['used_peak'], memory['scope_peak'])
    for model, samples in groups.items():
        require([s[0] for s in samples] == ['base', 'split', 'split', 'base'], 'pairs')
        require(all(s[1] == samples[0][1] for s in samples), 'requests')
        require(all(s[2] == samples[0][2] for s in samples), 'tokens')
        print(model, 'identical token lists', True)
        for field in ['prompt_per_second', 'client_ttft_ms', 'predicted_per_second', 'client_total_ms']:
            a, b = [mean(s[3][field] for s in samples if s[0] == arm) for arm in ('base', 'split')]
            print(field, a, b, 100 * (b / a - 1))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
