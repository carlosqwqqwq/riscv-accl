"""Check the output and the dispatch trace of one history-split attention case."""

GROUP_LINE = 'SPINE_FA_WIDE_GQA: GQA K/V-shared wide RVV attention enabled (G={})'
PARTS_LINE = 'SPINE_FA_WIDE_GQA: history split across {} parts (G={})'


def make_plan(text, arms=('base', 'split')):
    rows = text.splitlines()
    if len(rows) < 2 or rows[-1] != f'end {len(rows) - 1}':
        raise ValueError('incomplete_plan')
    cells = []
    for line in rows[:-1]:
        fields = line.split()
        if len(fields) != 13:
            raise ValueError('wrong_plan_field_count')
        (heads, queries, history, mask, sink, kind, values, tolerance, group, split_group, parts, threads,
         kv_heads) = fields
        case = dict(heads=int(heads), queries=int(queries), prompt_tokens=int(history), mask=mask,
                    sink=int(sink), kv_type=kind, values=int(values), tolerance=float(tolerance),
                    base_group=int(group), split_group=int(split_group), parts=int(parts), threads=int(threads),
                    kv_heads=int(kv_heads))
        case.update(group=f'{kv_heads}B', kind='operator', model=f'{kv_heads}B')
        for arm in arms:
            cells.append(dict(case, arm=arm, deadline_s=300,
                              cell_id=f"{len(cells) + 1:02}-{heads}h-{queries}q-{history}-{mask}-{sink}-{kind}-{arm}"))
    return cells


def parse_result(cell, output, trace):
    if not output.endswith('\n'):
        raise ValueError('truncated_result')
    fields = output.split()
    if len(fields) != 9 or fields[0] != 'history':
        raise ValueError('wrong_field_count')
    want = [str(cell['heads']), str(cell['queries']), str(cell['prompt_tokens']), cell['mask'],
            str(cell['sink']), cell['kv_type'], str(cell['values'])]
    if fields[1:8] != want:
        raise ValueError('wrong_shape')
    try:
        error = float(fields[8])
    except ValueError:
        raise ValueError('invalid_error') from None
    if not 0 <= error <= cell['tolerance']:
        raise ValueError('invalid_error')
    split = cell['arm'] == 'split' and cell['parts'] > 1
    group = cell['split_group'] if cell['arm'] == 'split' else cell['base_group']
    expected = [GROUP_LINE.format(group)]
    if split:
        expected.append(PARTS_LINE.format(cell['parts'], group))
    actual = [line for line in trace.splitlines() if line.startswith('SPINE_FA_WIDE_GQA:')]
    if sorted(actual) != sorted(expected):
        raise ValueError('wrong_dispatch')
    return dict(max_error=error)
