"""Calculate K1 memory traffic for the prompt and decode phases."""
import argparse
import csv
from decimal import Decimal
from itertools import groupby, pairwise
import json
import math
from pathlib import Path
from statistics import mean

from audit import check_batch, read, require


def samples(rows, config):
    """Match the port counters to each controller sample by time."""
    port = config['port']
    interval = config['interval_ms']
    scale = config['bytes_per_count']
    result = []
    for stamp, group in groupby(rows, key=lambda row: int(row[1])):
        summary, *ports = group
        require(summary[0] == 'S' and len(summary) == 8, 'controller record')
        require(all(row[0] == 'M' and len(row) == 6 for row in ports), 'port record')
        counters = [row for row in ports if row[3] == port]
        require(len(counters) == 1, f'{port} count at {stamp}')
        rd, wr = map(int, counters[0][4:])
        ms = int(summary[6])
        require(ms > 0 and min(rd, wr) >= 0, f'counters at {stamp}')
        if result:
            # Reject a gap or overlap of at least half a sample interval.
            gap = stamp - result[-1][0]
            require(gap > 0 and 2 * abs(gap - ms) < interval, f'sample gap at {stamp}')
        result.append((stamp, ms, rd * scale, wr * scale))
    return result


def phase_bytes(data, start_ms, end_ms):
    """Use the overlap with each sample to estimate the bytes in the full phase."""
    reads = writes = 0.0
    for previous, (end, _, rd, wr) in pairwise(data):
        start = previous[0]
        if end <= start_ms:
            continue
        if start >= end_ms:
            break
        fraction = (min(end_ms, end) - max(start_ms, start)) / (end - start)
        reads += rd * fraction
        writes += wr * fraction
    return reads, writes


def phases(data, config, offset, clock, metrics):
    """Select samples by end time. Use the first token as the phase boundary."""
    start, first, end = (clock[k] for k in ('start', 'first', 'end'))
    require(start < first < end and
            math.isclose((first - start) * 1000, metrics['client_ttft_ms']) and
            math.isclose((end - start) * 1000, metrics['client_total_ms']), 'client clock')
    require(data and data[0][0] <= (start + offset) * 1000 and
            data[-1][0] >= (end + offset) * 1000, 'sample coverage')
    result = {}
    for phase, left, right, rate in [('prefill', start, first, 'prompt_per_second'),
                                     ('decode', first, end, 'predicted_per_second')]:
        start_ms = (left + offset) * 1000
        end_ms = (right + offset) * 1000
        lo = start_ms + config['skip_start_ms']
        hi = end_ms - config['skip_end_ms']
        window = [row for row in data if lo <= row[0] <= hi]
        require(window, f'empty {phase} window')
        ms, rd, wr = map(sum, zip(*(row[1:] for row in window)))
        speed = metrics[rate]
        require(rd + wr > 0 and 0 < speed < math.inf, f'{phase} totals')
        full_rd, full_wr = phase_bytes(data, start_ms, end_ms)
        result[phase] = dict(samples=len(window), ms=ms, read_bytes=rd, write_bytes=wr,
                             phase_read_bytes=full_rd, phase_write_bytes=full_wr,
                             read_GB_s=rd / ms / 1e6, write_GB_s=wr / ms / 1e6,
                             read_fraction=rd / (rd + wr), estimated_read_GB_per_token=rd / ms / 1e6 / speed)
    return result


def report(root):
    """Read the plan and the records from a complete board run."""
    plan = read(root / 'plan.json')
    batch = root / 'measure'
    check_batch(plan, read(batch / 'summary.json'))
    require(int((root / 'batch.exit').read_text()) == 0, 'board run')
    cfg = read(root / 'windows.json')
    require(all(type(cfg[k]) is int and cfg[k] > 0 for k in ('interval_ms', 'bytes_per_count')), 'sample units')
    require(cfg['skip_start_ms'] >= cfg['interval_ms'] and cfg['skip_end_ms'] >= 0, 'window margins')
    offsets = [Decimal((root / f'clock.{key}').read_text()) for key in ('start', 'end')]
    require(abs(offsets[0] - offsets[1]) * 1000 < cfg['interval_ms'], 'clock drift')
    offset = float(mean(offsets))
    with (root / 'ddr.csv').open(newline='') as f:
        data = samples(csv.reader(f), cfg)
    result = {}
    for cell in plan['cells']:
        name = cell['cell_id']
        folder = batch / 'attempts' / name
        record = read(folder / 'attempt_result.json')
        require(record['cell_id'] == name and name not in result and record['status'] == 'passed', name)
        result[name] = phases(data, cfg, offset, read(folder / 'clock.json'), record['metrics'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(report(parser.parse_args().run), indent=2))
