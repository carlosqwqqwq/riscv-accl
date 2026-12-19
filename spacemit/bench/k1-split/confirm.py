"""Freeze the three K1 configurations before the first request."""
import json
from pathlib import Path
import sys

from board_worker import sha256_file


def make_plan(templates, cpu):
    cells = []
    for model in ('2B', '4B'):
        tpl = next(t for t in templates if t['model'] == model and t['arm'] == 'base')
        for arm in ('base', 'decode', 'split', 'split', 'decode', 'base', 'chat'):
            env = dict(SPINE_K1_SPLIT_FFN='0' if arm == 'base' else '2')
            if arm in ('split', 'chat'):
                env.update(SPINE_K1_SPLIT_PACK='1', SPINE_K1_SPLIT_PREFILL='3')
            cell = dict(tpl, cell_id=f'{len(cells)+1:02}-{model}-{arm}', arm=arm,
                        expected_cpu_sha256=cpu, env_extra=env)
            if arm == 'chat':
                cell.update(kind='chat', group='chat_' + model, arm='split', n_predict=24, prompt_tokens=0,
                            turns=[["My locker code is 482917. What is 17 + 25? Reply with only the number.", "42"],
                                   ["What is my locker code? Reply with only the six digits.", "482917"]])
            cells.append(cell)
    return dict(cells=cells, retry_count=0)


if __name__ == '__main__':
    from audit import check_prefill_plan

    cpu = sha256_file(Path('build/bin/libggml-cpu.so.0.16.0'))
    receipt = dict(libggml_cpu_sha256=cpu, patch_sha256=sha256_file(Path('delta.patch')))
    plan = make_plan(json.loads(Path(sys.argv[1]).read_text())['cells'], cpu)
    check_prefill_plan(plan['cells'])
    for key, obj in [('plan', plan), ('build-receipt', receipt)]:
        with open(key + '.json', 'x') as f:
            json.dump(obj, f, indent=2)
