"""Check the output and the dispatch trace of one K1 probe."""
import math

PATHS = {'f16': 'B1', 'q8_0': 'B1-Q8'}


def parse_result(cell, output, trace):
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
        for i, value in enumerate(stages):
            active = arm == ('packed' if i == 0 else 'profile')
            if not (0 < value < math.inf if active else value == 0):
                raise ValueError('invalid_stage_time')
    return dict(max_error=error, ms=ms, stages_ms=stages)
