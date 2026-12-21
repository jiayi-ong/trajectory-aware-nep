"""Synthetic DECODE-shaped data with known segment boundaries, for testing the pipeline.

Writes tests/data/synthetic.parquet, tests/data/truth.csv (true boundary transitions) and
tests/data/known_ids.txt (the made-up IDs that seg.sample must always include).
"""
from __future__ import annotations

import random
import uuid
from pathlib import Path

import pandas as pd

random.seed(7)
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

PY_A = [
    "import pandas as pd\n",
    "def load(path):\n    return pd.read_csv(path)\n",
    "def clean(df):\n    df = df.dropna()\n    return df\n",
    "def summarize(df):\n    return df.describe()\n",
    "def main():\n    df = clean(load('x.csv'))\n    print(summarize(df))\n",
]
PY_B = [
    "from flask import Flask\napp = Flask(__name__)\n",
    "@app.route('/')\ndef index():\n    return 'hello'\n",
    "@app.route('/health')\ndef health():\n    return {'ok': True}\n",
    "if __name__ == '__main__':\n    app.run()\n",
]
JS = [
    "const express = require('express');\n",
    "function add(a, b) {\n  return a + b;\n}\n",
    "const mul = (a, b) => {\n  return a * b;\n};\n",
    "module.exports = { add, mul };\n",
]


def grow(blocks, n_extra_tweaks=2):
    """States that add one block at a time, with small tweaks in between."""
    states, cur = [], ""
    for b in blocks:
        cur += b
        states.append(cur)
        for _ in range(random.randint(0, n_extra_tweaks)):
            cur = cur.replace("return", "return ", 1) if random.random() < 0.5 else cur + "# note\n"
            states.append(cur)
    return states


def rows_for(tid, states, outcome_files, gaps, user="u1", model="m1", t0=1_730_000_000):
    rows, t = [], t0
    for k, (s, of) in enumerate(zip(states, outcome_files)):
        t += gaps[k]
        rows.append(dict(outcome_completion_id=tid, edit_timestamp=float(t), is_outcome=False,
                         outcome_timestamp=float(t0), user_id=user, model=model,
                         edit_completion_id=str(uuid.UUID(int=random.getrandbits(128))), outcome=of[:40], outcome_snippet=of[:40],
                         outcome_full_snippet=of[:80], outcome_full_file=of, edit_snippet=s[-40:],
                         edit_full_file=s, edit_full_snippet=s[-80:]))
    return rows


rows, truth = [], []

# 1. smooth growth, one intent, no boundaries
s = grow(PY_A)
rows += rows_for("smooth-py", s, [PY_A[0]] * len(s), [60] * len(s))

# 2. exploratory detour then revert (no boundary; reversion should be flagged)
base = grow(PY_A[:3], 0)
detour = base[-1] + "def experimental(df):\n    for c in df:\n        print(c)\n    return df\n"
s = base + [detour, detour.replace("print(c)", "print(c, df[c].mean())"), base[-1], base[-1] + PY_A[3]]
rows += rows_for("revert-py", s, [PY_A[0]] * len(s), [60] * len(s))

# 3. context switch: different file mid-trajectory + long gap + outcome variant switch (true boundary)
s1, s2 = grow(PY_A[:3], 1), grow(PY_B, 1)
gaps = [60] * len(s1) + [6 * 3600] + [60] * (len(s2) - 1)
rows += rows_for("switch-py", s1 + s2, [PY_A[0]] * len(s1) + [PY_B[0]] * len(s2), gaps)
truth.append(("switch-py", len(s1)))  # transition (len(s1)-1 -> len(s1))

# 4. refactor: rename function across the file (large change, same intent, no boundary)
full = "".join(PY_A)
s = [full, full + "# todo\n", full.replace("clean", "preprocess") + "# todo\n", full.replace("clean", "preprocess")]
rows += rows_for("refactor-py", s, [PY_A[0]] * len(s), [90] * len(s))

# 5. empty snapshot in the middle + tied timestamps + duplicated event
s = grow(PY_A[:4], 0)
s = s[:2] + [""] + s[2:]
r = rows_for("empty-py", s, [PY_A[0]] * len(s), [30, 30, 30, 30, 0])
r.append(dict(r[1]))  # duplicate event id
rows += r

# 6. JS growth then a jump to a different JS module after a short gap (true boundary, no variant switch)
s1 = grow(JS, 1)
other = "class Cart {\n  constructor() { this.items = []; }\n  add(x) { this.items.push(x); }\n}\n"
s2 = [other, other + "export default Cart;\n"]
rows += rows_for("switch-js", s1 + s2, [JS[0]] * (len(s1) + 2), [45] * len(s1) + [1800, 45])
truth.append(("switch-js", len(s1)))

# 7-8. two made-up "known" trajectories, listed in tests/data/known_ids.txt, so the forced-inclusion logic
# of seg.sample is exercised. Real DECODE IDs never appear here: this repo is public.
KNOWN = ("known-1", "known-2")
for tid in KNOWN:
    s = grow(PY_B, 2)
    rows += rows_for(tid, s, [PY_B[0]] * len(s), [120] * len(s))

# 9-40. filler trajectories with random structure so stratified sampling has a population
for n in range(32):
    blocks = random.sample(PY_A + PY_B, k=random.randint(2, 6))
    s = grow(blocks, 2)
    tid = f"filler-{n:02d}"
    gaps = [random.choice([20, 60, 300]) for _ in s]
    if random.random() < 0.3 and len(s) > 3:
        k = random.randint(2, len(s) - 1)
        gaps[k] = 5 * 3600
        s = s[:k] + grow(random.sample(JS, 3), 1)
        gaps = gaps[:k + 1] + [60] * (len(s) - k - 1)
        truth.append((tid, k))
    rows += rows_for(tid, s, [blocks[0]] * len(s), gaps[:len(s)], user=f"u{n % 7}")

df = pd.DataFrame(rows)
df.to_parquet(OUT / "synthetic.parquet", index=False)
pd.DataFrame(truth, columns=["outcome_completion_id", "to_idx"]).to_csv(OUT / "truth.csv", index=False)
(OUT / "known_ids.txt").write_text("\n".join(KNOWN) + "\n", encoding="utf-8")
print(len(df), "rows,", df.outcome_completion_id.nunique(), "trajectories,", len(truth), "true boundaries")
