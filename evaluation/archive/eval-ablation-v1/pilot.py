"""Local DECODE sensitivity check. Print aggregate counts only."""
from pathlib import Path
from itertools import groupby
import pandas as pd
import pyarrow.parquet as pq
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.stability import stable_f1_evidence, pool_stable_f1
from nep_eval.metrics.edit_f1 import edit_f1_evidence, pool_edit_f1


def windows(root):
    columns = ['user_id', 'outcome_completion_id', 'edit_timestamp', 'edit_full_file']
    files = sorted(root.glob('train-*.parquet'))
    if len(files) != 2:
        raise ValueError('Expected both DECODE train shards')
    rows = pq.read_table(files, columns=columns).to_pandas().dropna()
    for (user, stream), group in rows.groupby(columns[:2]):
        if group.edit_timestamp.duplicated().any():
            continue
        states = [s for s, _ in groupby(group.sort_values('edit_timestamp').edit_full_file)]
        if len(states) >= 5 and max(map(len, states[-5:])) <= 10000:
            yield user, stream, states[-5:]


def run(windows):
    cases = list(windows)
    print('streams', len(cases), 'developers', len({u for u, _, _ in cases}))
    for name, index in [('previous', 0), ('next_oracle', 2)]:
        items = [MetricInput(str(i), u, t, 1, s[1], s[index], tuple(s[2:]))
                 for i, (u, t, s) in enumerate(cases)]
        for k in (1, 2, 3):
            params = dict(k=k, gap_allowance=0)
            evidence = edit_f1_evidence if k == 1 else stable_f1_evidence
            pool = pool_edit_f1 if k == 1 else pool_stable_f1
            table = pd.DataFrame([evidence(x, params)[0] for x in items])
            ref = 'n_ref_blocks' if k == 1 else 'n_stable_ref'
            score = pool(table, params)['edit_f1' if k == 1 else 'stable_f1']
            print(name, k, table.n_pred_blocks.sum(), table[ref].sum(), table.match_credit.sum(), score)


if __name__ == '__main__':
    root = Path.home() / '.cache/huggingface/hub/datasets--jtliang--decode/snapshots'
    run(windows(root / '146f016c223e44647a89d908b47a6570bba4e52b/data'))
