import ast
import math
from pathlib import Path

import pytest

from intent_mlops.retraining.pseudo_unknown import budget_threshold


def test_gpu_calibration_matches_local_and_rejects_nonknown():
    tree = ast.parse(Path('kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'calibrate_known_budget')
    env = {'math': math}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<calibration>', 'exec'), env)  # noqa: S102 -- isolated local function, no GPU entrypoint
    rows = [{'source_sample_id': str(i), 'category': 'known', 'prototype_distance': i / 1000}
            for i in range(100)]
    plan = {'sample_ids': [r['source_sample_id'] for r in rows], 'alpha': .03}
    assert env['calibrate_known_budget'](rows, plan) == budget_threshold([r['prototype_distance'] for r in rows])
    rows.append({'source_sample_id': 'oos', 'category': 'true_oos', 'prototype_distance': 999})
    assert env['calibrate_known_budget'](rows, plan) == budget_threshold([r['prototype_distance'] for r in rows[:-1]])
    plan['sample_ids'].append('oos')
    with pytest.raises(ValueError, match='known-only'):
        env['calibrate_known_budget'](rows, plan)
