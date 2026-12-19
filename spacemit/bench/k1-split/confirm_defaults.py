"""Freeze the K1 default-on plans before the first request."""
import json
from pathlib import Path
import sys

from board_worker import sha256_file

PAIR_ARMS = ('base', 'default')
SHORT_PAIRS = PAIR_ARMS + PAIR_ARMS[::-1]
SHORT_ARMS = SHORT_PAIRS + ('chat',)
LONG_SHAPES = (
    ('2B', 16384, 20480, 3600),
    ('4B', 16384, 20480, 5400),
    ('2B', 32768, 36864, 7200),
    ('4B', 32768, 36864, 12600),
)
CHAT_TURNS = (
    ('My locker code is 482917. What is 17 + 25? Reply with only the number.', '42'),
    ('What is my locker code? Reply with only the six digits.', '482917'),
)
CHAT_ANSWERS = tuple(turn[1] for turn in CHAT_TURNS)


def base_template(templates, model):
    return next(t for t in templates if t['model'] == model and t['arm'] == 'base')


def make_short_plan(templates, cpu):
    cells = []
    for model in ('2B', '4B'):
        tpl = base_template(templates, model)
        for arm in SHORT_ARMS:
            env = {'SPINE_K1_SPLIT_FFN': '0'} if arm == 'base' else {}
            cell = dict(tpl, cell_id=f'{len(cells)+1:02}-{model}-{arm}', arm=arm,
                        expected_cpu_sha256=cpu, split_defaults=True, env_extra=env)
            if arm == 'chat':
                cell.update(kind='chat', group='chat_' + model, arm='default', n_predict=24,
                            prompt_tokens=0, turns=[list(t) for t in CHAT_TURNS])
            cells.append(cell)
    return dict(cells=cells, retry_count=0)


def make_long_plan(templates, cpu):
    cells = []
    for model, prompt, context, deadline in LONG_SHAPES:
        tpl = base_template(templates, model)
        cells.append(dict(tpl, cell_id=f'{len(cells)+1:02}-{model}-p{prompt}', model=model,
                          group=f'{model}-p{prompt}', kind='timing_recall', arm='default',
                          prompt_tokens=prompt, n_predict=64, context=context, deadline_s=deadline,
                          expected_cpu_sha256=cpu, split_defaults=True, env_extra={}))
    return dict(cells=cells, retry_count=0)


if __name__ == '__main__':
    from audit import check_default_long_plan, check_default_short_plan

    cpu = sha256_file(Path('build/bin/libggml-cpu.so.0.16.0'))
    receipt = dict(libggml_cpu_sha256=cpu, patch_sha256=sha256_file(Path('delta.patch')))
    templates = json.loads(Path(sys.argv[1]).read_text())['cells']
    short = make_short_plan(templates, cpu)
    long_plan = make_long_plan(templates, cpu)
    check_default_short_plan(short['cells'])
    check_default_long_plan(long_plan['cells'])
    for key, obj in [('plan-short', short), ('plan-long', long_plan), ('build-receipt', receipt)]:
        with open(key + '.json', 'x') as f:
            json.dump(obj, f, indent=2)
