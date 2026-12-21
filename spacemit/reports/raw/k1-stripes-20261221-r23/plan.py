from pathlib import Path
import json
from history_result import make_plan

reference = Path('base.plan').read_text()
if reference != Path('stripes.plan').read_text():
    raise ValueError('plan_mismatch')
shapes = make_plan(reference, ('split',))
cells = []
for heads in (8, 16):
    for queries, history in ((2,1000), (32,512 if heads == 8 else 256), (32,2048), (32,32768)):
        case, = [c for c in shapes if c['queries']==queries and c['heads']==heads and c['prompt_tokens']==history
                 and c['mask']=='causal' and not c['sink'] and c['kv_type']=='f16']
        for binary in ('base', 'stripes', 'stripes', 'base'):
            cells.append(dict(case, binary=binary, cell_id=f"{len(cells)+1:02}-{heads}h-{queries}q-{history}-{binary}"))
with open('plan.json','x') as f:
    json.dump(dict(cells=cells,retry_count=0),f,indent=2)
