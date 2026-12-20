"""Build the blind 12-row human check: a local page and a blank sheet to record the answers.

    python build_human_check.py real         -> $LABELING_DIR/human_check/human_check.html and human_check_sheet.xlsx
    python build_human_check.py test <dir>   -> <dir>/test_page.html, using made-up code only

LABELING_DIR (never committed) defaults to ~/decode_labeling.

How rows are chosen (handoff step 4): with a fixed seed, pick up to 6 rows where the AIs disagree, then fill the rest
with rows where they agree, using both answers if possible. Trajectories are shuffled, and rows from the same one stay
together in order. The outputs and printed messages don't include AI answers, why rows were picked or any counts by
type of row.
"""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Font
from openpyxl.worksheet.datavalidation import DataValidation

LAB = Path(os.environ.get("LABELING_DIR", Path.home() / "decode_labeling"))
HERE = Path(__file__).resolve().parent  # template.html sits next to this script
OUT = LAB / "human_check"
GUIDE = HERE.parents[1] / "labeling_guide.md"
ID = "outcome_completion_id"
SEED, TOTAL, MAX_DISAGREE = 13, 12, 6
REVIEWER = "Human reviewer"


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        sys.exit("STOPPED: " + msg)


def choose(merged):
    rng = random.Random(SEED)
    m = merged.sort_values("transition_id")
    a, b = m["boundary_A"].str.lower(), m["boundary_B"].str.lower()
    assert a.isin(["y", "n"]).all() and b.isin(["y", "n"]).all()
    disagree = list(m.index[a != b])
    yes, no = list(m.index[(a == b) & (a == "y")]), list(m.index[(a == b) & (a == "n")])
    picked = rng.sample(disagree, min(MAX_DISAGREE, len(disagree)))
    rest = TOTAL - len(picked)
    half = rest // 2 + (rest % 2 and rng.random() < 0.5)
    n_yes = min(half, len(yes))
    n_no = min(rest - n_yes, len(no))
    n_yes = min(rest - n_no, len(yes))
    picked += rng.sample(yes, n_yes) + rng.sample(no, n_no)
    rows = m.loc[picked, ["transition_id", ID, "from_idx", "to_idx"]]
    order = sorted(rows[ID].unique())
    rng.shuffle(order)
    rank = {t: k for k, t in enumerate(order)}
    return rows.assign(_r=rows[ID].map(rank)).sort_values(["_r", "to_idx"]).drop(columns="_r").reset_index(drop=True)


def page(items, trajs, guide):
    body = {"items": items, "trajs": trajs, "guide": guide, "reviewer": REVIEWER}
    body["build"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
    # Escaping "<" stops any text in the code from closing the data block or becoming HTML
    data = json.dumps(body).replace("<", "\\u003c")
    template = (HERE / "template.html").read_text(encoding="utf-8")
    assert template.count("__DATA__") == 1
    return template.replace("__DATA__", data), body


def real():
    check(not OUT.exists(), "the human_check folder doesn't exist yet")
    merged = pd.read_excel(LAB / "merged_labels.xlsx", sheet_name="labels")
    check(len(merged) == 64, "the merged file has 64 rows")
    rows = choose(merged)
    check(len(rows) == TOTAL and rows["transition_id"].is_unique, f"picked {TOTAL} different rows")

    wb = openpyxl.load_workbook(LAB / "backup/label_sheet_A.xlsx", read_only=True)
    source = {r[0]: r for r in wb["labels"].iter_rows(min_row=2, max_col=5, values_only=True)}
    check(all(list(source[r.transition_id][1:4]) == [getattr(r, ID), r.from_idx, r.to_idx]
              for r in rows.itertuples()), "row details match the blank backup sheet")

    cols = [ID, "idx", "edit_ts", "edit_full_file", "is_empty"]
    snaps = pd.read_parquet(LAB / "backup/snapshots.parquet", columns=cols).sort_values([ID, "idx"])
    order = list(dict.fromkeys(rows[ID]))
    trajs = []
    for t in order:
        g = snaps[snaps[ID] == t]
        assert list(g["idx"]) == list(range(len(g)))
        trajs.append({"snaps": [{"ts": r.edit_ts.timestamp(), "code": "" if r.is_empty else r.edit_full_file,
                                 "empty": bool(r.is_empty)} for r in g.itertuples()]})
    items = [{"id": r.transition_id, "t": order.index(getattr(r, ID)), "from": int(r.from_idx), "to": int(r.to_idx)}
             for r in rows.itertuples()]
    html, body = page(items, trajs, GUIDE.read_text(encoding="utf-8"))
    check(all(set(i) == {"id", "t", "from", "to"} for i in items)
          and all(set(s) == {"ts", "code", "empty"} for t in trajs for s in t["snaps"]),
          "the page's data has only row positions, code, times and empty flags (plus the guide)")

    OUT.mkdir()
    (OUT / "human_check.html").write_text(html, encoding="utf-8", newline="\n")
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "labels"
    ws.append(["row", "transition_id", "trajectory", "from_idx", "to_idx", "minutes_since_prev",
               "boundary here? (Y/N)", "confidence (1-3, optional)", "notes (optional)"])
    for k, r in enumerate(rows.itertuples(), 1):
        ws.append([k, *source[r.transition_id], None, None, None])
    for c, w in zip("ABCDEFGHI", (6, 13, 40, 9, 8, 18, 20, 25, 40)):
        ws.column_dimensions[c].width = w
    for c in ws[1]:
        c.font = Font(bold=True)
    for rng, opts in ((f"G2:G{TOTAL + 1}", '"Y,N"'), (f"H2:H{TOTAL + 1}", '"1,2,3"')):
        dv = DataValidation(type="list", formula1=opts, allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(rng)
    ws.freeze_panes = "G2"
    about = book.create_sheet("about")
    for line in (["reviewer", REVIEWER], ["page build", body["build"]],
                 ["instructions", "Blank record. Use human_check.html; the answers will be copied here afterward."]):
        about.append(line)
    book.save(OUT / "human_check_sheet.xlsx")

    back = openpyxl.load_workbook(OUT / "human_check_sheet.xlsx")["labels"]
    vals = [[c.value for c in r] for r in back.iter_rows(min_row=2, max_col=9)]
    check([v[1] for v in vals] == [i["id"] for i in items] and all(x is None for v in vals for x in v[6:]),
          "the sheet has the same 12 rows in the same order, with blank answers")
    block = html.split('<script type="application/json" id="data">')[1].split("</script>")[0]
    check(json.loads(block) == body and "<" not in block, "the page's data is escaped and reads back exactly")
    print("page size:", f"{(OUT / 'human_check.html').stat().st_size:,} bytes")


def test(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = "def add(a, b):\n    return a + b\n" + "".join(f"\n# filler line {k}" for k in range(30))
    tricky = base + "\n</script><script>window.HACKED = 1</script><img src=x onerror=\"window.HACKED = 1\">\n<!-- <script>"
    t0 = 1_700_000_000
    one = [base, base.replace("a + b", "b + a"), tricky, tricky + "\nprint(add(1, 2))", base]
    two = ["x = 1\n", "x = 1\r\n", "", "y = 2\n"]
    trajs = [{"snaps": [{"ts": t0 + 45 * k ** 4, "code": c, "empty": False} for k, c in enumerate(one)]},
             {"snaps": [{"ts": t0 + 90000 * k, "code": c, "empty": c == ""} for k, c in enumerate(two)]}]
    items = [{"id": "X1", "t": 0, "from": 1, "to": 2}, {"id": "X2", "t": 0, "from": 3, "to": 4},
             {"id": "X3", "t": 1, "from": 0, "to": 1}]
    html, _ = page(items, trajs, GUIDE.read_text(encoding="utf-8"))
    (folder / "test_page.html").write_text(html, encoding="utf-8", newline="\n")
    print("wrote", folder / "test_page.html")


if __name__ == "__main__":
    real() if sys.argv[1] == "real" else test(sys.argv[2])
