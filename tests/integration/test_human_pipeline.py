"""End-to-end test of human labelling on a synthetic trajectory_v3 run, with a fake Claude client.

The steps are those of notebooks/human_sheet.ipynb and notebooks/human_review.ipynb: frame and draw, rebuild the
windows against their saved prompts, render the page, read three labellers' exports, apply a rule, and complete the
run's labels. The run is the one of test_traj_windows_pipeline: 4 windows whose answers are "unclear" at T1, "yes"
at T2 and "no" elsewhere; the second window of stream 2 starts with 2 context steps.
"""
import json
import re
from pathlib import Path

import pandas as pd

from nep_traj_analysis.human.consensus import ConsensusRule, apply_rules, final_labels
from nep_traj_analysis.human.draw import KEY_COLUMNS, draw_items, step_frame
from nep_traj_analysis.human.responses import FORMAT, read_responses
from nep_traj_analysis.human.sheet import (form_fields, labelling_rules, make_sheet_id, render_sheet, window_inputs,
                                           window_view)
from nep_traj_analysis.prompts import load_prompt
from nep_traj_analysis.run_files import read_csv
from nep_traj_analysis.windows.render import render_window
from nep_traj_analysis.windows.stages import run_annotate, run_prepare, window_paths
from test_traj_windows_pipeline import CONFIG_V3, answer_v3, make_config
from traj_helpers import FakeClient

RULE = ConsensusRule("majority", 1, True, False, ["high", "medium", "low", "unknown"])


def write_export(folder: Path, sheet_id: str, labeller: str, fields: list[str], rows: list[dict]) -> None:
    data = {"format": FORMAT, "sheet_id": sheet_id, "labeller": labeller, "exported_utc": "2026-12-14T10:00:00Z",
            "fields": fields, "items": rows}
    (folder / f"labels_{sheet_id}_{labeller}.json").write_text(json.dumps(data), encoding="utf-8")


def test_a_sheet_from_a_run_to_its_final_labels(tmp_path: Path) -> None:
    config = make_config(tmp_path, CONFIG_V3, run_id="test_v3", exclude_runs=[])
    run_prepare(config)
    run_annotate(config, client=FakeClient(answer_v3))
    raw = window_paths(config).raw_dir
    labels = read_csv(raw / "labels.csv").astype({"t": int})
    spec = load_prompt("trajectory_v3")
    fields = form_fields(spec.schema)
    names = [f["name"] for f in fields]

    # The sheet: every "yes" and "unclear" step and three "no" steps, any number per window.
    frame = step_frame({"test_v3": labels}, "intent_change")
    assert frame["stratum"].value_counts().to_dict() == {"no": 20, "yes": 3, "unclear": 3}  # 2 context steps left out
    items = draw_items(frame, {"yes": "all", "unclear": "all", "no": 3}, None, seed=5)
    assert len(items) == 9

    windows = read_csv(raw / "windows.csv").set_index("window_id")
    shown = read_csv(raw / "steps.csv").astype({"t": int})
    states = pd.read_parquet(tmp_path / "clean" / "states.parquet")
    views, neutral = {}, {}
    for i, window_id in enumerate(dict.fromkeys(items["window_id"]), start=1):
        window = windows.loc[window_id]
        texts_by_pos = states[states["stream_id"] == int(window["stream_id"])].set_index("pos")["text"]
        texts, step_views = window_inputs(texts_by_pos, int(window["first_pos"]), int(window["last_pos"]),
                                          shown[shown["window_id"] == window_id])
        assert render_window(spec, texts, step_views) == (raw / "prompts" / f"{window_id}.txt").read_bytes().decode()
        neutral[window_id] = f"W{i:02d}"
        views[neutral[window_id]] = window_view(texts, step_views, items.loc[items["window_id"] == window_id, "t"].tolist(),
                                              window["family"])
    key = items[KEY_COLUMNS]
    sheet_id = make_sheet_id("test", key.to_csv(index=False, lineterminator="\n"), spec.sha256, None)
    page_items = [{"item_id": r["item_id"], "window": neutral[r["window_id"]], "target": int(r["t"])}
                  for r in items.to_dict("records")]
    page = render_sheet(sheet_id, fields, views, page_items, labelling_rules(spec.system), None)
    payload = re.search(r'<script type="application/json" id="sheet-data">(.*?)</script>', page, re.S).group(1)
    data = json.loads(payload)
    assert data["items"] == page_items and set(data["windows"]) == set(neutral.values())
    assert not any(window_id in page for window_id in windows.index)  # blind: no window IDs on the page

    # Three labellers give the run's labels, with two exceptions on the first "yes" item: L2 answers "no" there,
    # and L3 leaves it incomplete. Its intent votes are then a tie, which the majority rule leaves disputed.
    model = key.merge(labels, on=["window_id", "t"])[["item_id", *names]]
    first_yes = model.loc[model["intent_change"] == "yes", "item_id"].iloc[0]
    folder = tmp_path / "responses"
    folder.mkdir()
    for code in ("L1", "L2", "L3"):
        rows = []
        for r in model.to_dict("records"):
            row = {**r, "rules_do_not_settle": False}
            if code == "L2" and r["item_id"] == first_yes:
                row["intent_change"] = "no"
            if code == "L3" and r["item_id"] == first_yes:
                row["confidence"] = ""
            rows.append(row)
        write_export(folder, sheet_id, code, names, rows)
    answers, summary = read_responses(folder, sheet_id, key["item_id"].tolist(), fields, None)
    assert summary["complete"].tolist() == [9, 9, 8] and summary["incomplete"].tolist() == [0, 0, 1]

    table = apply_rules(answers, model, names, RULE)
    intent = table[table["field"] == "intent_change"].set_index("item_id")
    assert intent.loc[first_yes, ["votes", "status", "vs_model"]].tolist() == ["no 1, yes 1", "disputed",
                                                                               "no consensus"]
    assert (intent.drop(index=first_yes)["vs_model"] == "agrees").all()

    steps = labels.loc[~labels["is_context"].astype(bool), ["window_id", "t", "edit_kind", "file_identity",
                                                            "intent_change"]]
    final = final_labels(steps, table, key)
    assert final["intent_change_source"].value_counts().to_dict() == {"model": 17, "human": 8, "humans disputed": 1}
    on_sheet = final.merge(key[["item_id", "window_id", "t"]], on=["window_id", "t"]).set_index("item_id")
    assert on_sheet.loc[first_yes, "intent_change"] == "unclear"
    assert (final["edit_kind_source"] == "human").sum() == 9
