import json
from pathlib import Path
from history_result import make_plan

prior = Path('board/k1-stripes-20261221-r23')
shapes = make_plan((prior / 'base.plan').read_text(), ('split',))
assert (prior / 'base.plan').read_bytes() == (prior / 'stripes.plan').read_bytes()
cells = []
for cycle in range(4):
    for heads in (8, 16):
        cutoff = 512 if heads == 8 else 256
        sizes = [(2,1000), (7,1000), (32,cutoff-1), (32,cutoff), (32,2048)]
        if cycle % 2 == 0:
            sizes.append((32,32768))
        for queries, history in sizes:
            case, = [c for c in shapes if c['queries']==queries and c['heads']==heads and c['prompt_tokens']==history
                     and c['mask']=='causal' and not c['sink'] and c['kv_type']=='f16']
            for binary in ('base', 'stripes', 'stripes', 'base'):
                cells.append(dict(case, binary=binary, cell_id=f"{len(cells)+1:03}-{heads}h-{queries}q-{history}-{binary}"))
with open('r27/plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
print(len(cells))
