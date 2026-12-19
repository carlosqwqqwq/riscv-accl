"""Check the raw records before you use a pair."""
import csv
import json
import math
from pathlib import Path
import sys
from collections import Counter
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'spacemit/bench/finals-candidates'))
from worker import BUDGET, CAP, RESERVE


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
    shapes = {'2B': (24, 2048, 6144), '4B': (32, 2560, 9216)}
    layers, hidden, intermediate = shapes[cell['model']]
    size = hidden * intermediate // 32 * 18 // 2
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
    summary = read(injection_root / 'summary.json')
    require(summary['planned'] == 5 and not summary['gate_passed'], 'injection_gate')
    require([r['status'] for r in summary['records']] == ['failed'] * 4 + ['passed'], 'injection_records')


def check_stream(events, expected):
    last = events[-1]
    require(last['stop'] and not last['truncated'], 'stream')
    answer = ''.join(e['content'] for e in events).strip()
    if expected is not None:
        require(last['stop_type'] == 'eos' and answer == expected, 'chat')
    else:
        require(last['stop_type'] == 'limit' and answer.splitlines()[:1] == ['739261'], 'recall')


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
    receipt = read(receipt_file) if receipt_file.exists() else None
    injection_dir = root.parent / 'injection'
    if (injection_dir / 'summary.json').exists():
        check_injection(injection_dir)
    groups = {}
    for cell in plan:
        name = cell['cell_id']
        folder = root / 'attempts' / name
        result = read(folder / 'attempt_result.json')
        require(result['status'] == 'passed' and result['client_exit'] == 0, name)
        require(result['failure_reason'] is None and result['server_exit'] in (0, -15), f'{name}_server')
        require(result['library'].endswith('/build/bin/libggml-cpu.so.0.16.0'), f'{name}_library')
        if receipt is not None:
            require(receipt['libggml_cpu_sha256'] == cell['expected_cpu_sha256'], f'{name}_sha256')
        memory = result['memory']
        with (folder / 'memory.csv').open() as f:
            check_memory(memory, list(csv.DictReader(f)))
        lines = (folder / 'server.log').read_text().splitlines()
        check_weights(cell, lines, memory['packed'])
        for path, expected in ([(folder / str(i), turn[1]) for i, turn in enumerate(cell['turns'])]
                               if cell['kind'] == 'chat' else [(folder, None)]):
            events = [json.loads(s[5:]) for s in (path / 'output.sse').read_text().splitlines() if s.startswith('data:')]
            check_stream(events, expected)
            if expected is None:
                ids = [token for e in events for token in e['tokens']]
                metrics = result['metrics']
                check_speed(events[-1], cell, metrics, ids)
                groups.setdefault(cell['model'], []).append((cell['arm'], read(path / 'request.json'), ids, metrics))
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
