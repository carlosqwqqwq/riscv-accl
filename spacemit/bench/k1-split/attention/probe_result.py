"""Check the output and the dispatch trace of one K1 probe."""
import math

PATHS = {'f16': 'B1', 'q8_0': 'B1-Q8'}


def make_plan(text):
    rows = text.splitlines()
    if len(rows) < 2 or rows[-1] != f'end {len(rows) - 1}':
        raise ValueError('incomplete_plan')
    cells = []
    for line in rows[:-1]:
        heads, n, arm, threads, kv, values, tolerance = line.split()
        model = f'{kv}B'
        cells.append(dict(cell_id=f'{len(cells)+1:02}-{model}-{n}-{arm}', group=model, kind='operator',
                          model=model, heads=int(heads), prompt_tokens=int(n), threads=int(threads),
                          kv_type=arm if arm in PATHS else 'f16', arm=arm, deadline_s=120,
                          kv_heads=int(kv), values=int(values), tolerance=float(tolerance)))
    return cells


def parse_result(cell, output, trace):
    if not output.endswith('\n'):
        raise ValueError('truncated_result')
    arm = cell['arm']
    n, heads = cell['prompt_tokens'], cell['heads']
    fields = output.split()
    if len(fields) != (6 if arm in PATHS else 13):
        raise ValueError('wrong_field_count')
    if fields[:4] != [arm, str(heads), str(n), str(cell['values'])]:
        raise ValueError('wrong_shape')
    error, ms, *stages = map(float, fields[4:])
    if not 0 <= error <= cell['tolerance'] or not 0 < ms < math.inf:
        raise ValueError('invalid_error_or_time')
    if arm in PATHS:
        workers = cell['threads']
        step = n // workers
        expected = [
            f"K1_FA path={PATHS[arm]} heads={heads} kv_heads={cell['kv_heads']} history={n} "
            f"chunk={i * step}:{(i + 1) * step} worker={i} workers={workers}"
            for i in range(workers)
        ]
        actual = [line for line in trace.splitlines() if line.startswith('K1_FA path=')]
        if sorted(actual) != sorted(expected):
            raise ValueError('wrong_dispatch')
    else:
        group = heads // (cell['kv_heads'] if arm == 'split' else cell['threads'])
        expected = f'SPINE_FA_WIDE_GQA: GQA K/V-shared wide RVV attention enabled (G={group})'
        groups = [line for line in trace.splitlines() if line.startswith('SPINE_FA_WIDE_GQA:')]
        if groups != [expected]:
            raise ValueError('wrong_group')
        for i, value in enumerate(stages):
            active = arm == ('packed' if i == 0 else 'profile')
            if not (0 < value < math.inf if active else value == 0):
                raise ValueError('invalid_stage_time')
    return dict(max_error=error, ms=ms, stages_ms=stages)
