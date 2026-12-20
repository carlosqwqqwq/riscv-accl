"""Recheck one history-split operator batch from its raw records."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from history_result import parse_result


def check(root):
    root = Path(root)
    plan = json.loads((root / 'plan.json').read_text())['cells']
    summary = json.loads((root / 'measure/summary.json').read_text())
    counts = dict(passed=len(plan), failed=0, incomplete=0, blocked=0, unattempted=0)
    if summary['counts'] != counts or summary['planned'] != len(plan) or not summary['gate_passed']:
        raise ValueError(f"batch counts {summary['counts']}")
    worst, values, parts_lines = 0.0, 0, 0
    for cell in plan:
        folder = root / 'measure' / 'attempts' / cell['cell_id']
        result = json.loads((folder / 'attempt_result.json').read_text())
        if result['status'] != 'passed' or result['failure_reason'] is not None:
            raise ValueError(f"status {result['status']} {result['failure_reason']}: {cell['cell_id']}")
        trace = (folder / 'error.log').read_text()
        fields = parse_result(cell, (folder / 'output.log').read_text(), trace)
        if fields != result['metrics']:
            raise ValueError(f"metrics {result['metrics']}: {cell['cell_id']}")
        worst = max(worst, fields['max_error'])
        values += cell['values']
        parts_lines += int('history split across' in trace)
    expected_lines = sum(1 for cell in plan if cell['arm'] == 'split' and cell['parts'] > 1)
    if parts_lines != expected_lines:
        raise ValueError(f'parts lines {parts_lines} != {expected_lines}')
    return dict(cells=len(plan), values=values, worst=worst, parts_lines=parts_lines)


if __name__ == '__main__':
    print(check(sys.argv[1]))
