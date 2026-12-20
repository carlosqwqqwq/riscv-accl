"""Measure the finish gap between the K1 clusters for each matrix shape."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from audit import MICROBATCH, check_batch, read, require
from worker import OUTPUT_HEAD, check_split, prefill_columns, split_settings, split_shapes


def expected_shapes(cell, rows):
    """Get the shape and the RVV width from the model and the plan."""
    share = split_settings(cell)[1]
    return {name: (k, n, n // 2 if rows == 1 else prefill_columns(n, share))
            for name, (k, n) in split_shapes(cell, include_head=rows == 1).items()}


def timed_blocks(lines, threads, shapes, rows):
    """Match all ranks for a full prefill block or a single decode row."""
    ranks = {i: [] for i in range(threads)}
    blocks = 0
    warm_heads = 0
    if OUTPUT_HEAD in shapes:
        first_request = next(i for i, line in enumerate(lines) if 'processing task,' in line)
        warm_heads = sum(line.startswith('split-head ') for line in lines[:first_request])
    marker = ('split-run blk.0.ffn_up.weight' if rows == 1 else
              f'split-prefill blk.0.ffn_up.weight {rows} ')
    for line in lines:
        if line.startswith(marker):
            blocks += 1
        elif line.startswith('finish '):
            _, rank, name, *fields = line.split()
            size, k, n, cols, start, end = map(int, fields)
            if size == rows:
                require(shapes.get(name) == (k, n, cols), 'matrix shape')
                ranks[int(rank)].append((name, start, end))

    require(blocks > 0, 'missing full blocks')
    seen = Counter()
    groups = defaultdict(list)
    previous_end = 1
    for records in zip(*ranks.values(), strict=True):
        name = records[0][0]
        require(all(item[0] == name for item in records), 'rank mismatch')
        seen[name] += 1
        # The graph synchronizes all ranks between split matrices.
        require(all(previous_end <= start < end for _, start, end in records), 'clock')
        ends = [item[2] for item in records]
        previous_end = max(ends)
        if name == OUTPUT_HEAD and seen[name] <= warm_heads:
            continue
        # Rank 0 writes the layer 0 log before it reads the end time.
        if name.startswith('blk.0.'):
            continue
        start = min(item[1] for item in records)
        ime = max(ends[:threads // 2])
        rvv = max(ends[threads // 2:])
        groups[shapes[name]].append((previous_end - start, rvv - ime))
    counts = {name: blocks for name in shapes}
    if OUTPUT_HEAD in shapes:
        # The output projection also runs on the last row of the prompt.
        counts[OUTPUT_HEAD] = sum(line.startswith('split-head ') for line in lines)
    require(seen == counts, 'matrix count')
    return groups


def summarize(groups):
    """Return the median span and the median RVV minus IME finish time in microseconds."""
    for shape, values in sorted(groups.items()):
        spans, gaps = zip(*values)
        yield (*shape, len(values), median(spans) / 1000, median(gaps) / 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--decode', action='store_true', help='Select the single-row calls.')
    args = parser.parse_args()
    rows = 1 if args.decode else MICROBATCH
    batch = args.batch
    plan = read(batch / 'plan.json')
    check_batch(plan, read(batch / 'summary.json'))
    print('cell K N RVV_columns calls span_us gap_us')
    for cell in plan['cells']:
        name = cell['cell_id']
        lines = (batch / 'attempts' / name / 'server.log').read_text().splitlines()
        check_split(cell, lines, [])
        groups = timed_blocks(lines, cell['threads'], expected_shapes(cell, rows), rows)
        for row in summarize(groups):
            print(name, *row)


if __name__ == '__main__':
    main()
