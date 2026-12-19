"""Freeze two pairs per model."""
from pathlib import Path
import json
import sys
import board_worker as base

cpu = base.sha256_file(Path('build/bin/libggml-cpu.so.0.16.0'))
receipt = dict(libggml_cpu_sha256=cpu, patch_sha256=base.sha256_file(Path('split.patch')))
templates = json.loads(Path(sys.argv[1]).read_text())['cells']
cells = []
for model in ('2B', '4B'):
    template = next(c for c in templates if c['arm'] == 'merged_default' and c['model'] == model)
    for arm in ('base', 'split', 'split', 'base'):
        cells.append(dict(template, cell_id=f'{len(cells)+1:02}-{model}-{arm}', arm=arm,
                          group=model, port=18598, prompt_tokens=128, n_predict=32, deadline_s=245,
                          expected_cpu_sha256=cpu, env_extra={'SPINE_K1_SPLIT_FFN': str(int(arm == 'split'))}))
    for arm in ('base', 'split'):
        template = next(c for c in cells if c['model'] == model and c['arm'] == arm)
        cells.append(dict(template, cell_id=f'{len(cells)+1:02}-{model}-{arm}-chat',
                          kind='chat', group='chat_' + model, n_predict=24, prompt_tokens=0,
                          turns=[["My locker code is 482917. What is 17 + 25? Reply with only the number.", "42"],
                                 ["What is my locker code? Reply with only the six digits.", "482917"]]))
for name, obj in [('build-receipt', receipt), ('plan', dict(retry_count=0, cells=cells))]:
    with Path(name + '.json').open('x') as out:
        json.dump(obj, out, indent=2)
