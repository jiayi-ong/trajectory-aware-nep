"""Three controlled examples. The predictor always inserts one line."""
import pytest
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.edit_f1 import edit_f1_evidence
from nep_eval.metrics.stability import stable_f1_evidence


@pytest.mark.parametrize('case,expected', [('kept', 1), ('removed', 0), ('restored', 0)])
def test_retention(case, expected):
    x = 'x = 1\n'
    y = x + 'print(x)\n'
    z = 'x = 2\n'
    futures = {'kept': (y, y + '# check\n', y + '# done\n'),
               'removed': (y, x, z),
               'restored': (y, x, y)}
    item = MetricInput(case, 'demo', 'example', 0, x, y, futures[case])
    assert edit_f1_evidence(item, {})[0]['match_credit'] == 1
    row = stable_f1_evidence(item, dict(k=3, gap_allowance=0))[0]
    assert row['n_pred_blocks'] == 1
    assert row['match_credit'] == row['n_stable_ref'] == expected
