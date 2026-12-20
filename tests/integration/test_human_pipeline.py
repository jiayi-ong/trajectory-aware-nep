"""End-to-end test of a label batch on a synthetic trajectory_v3 run, with a fake Claude client.

The steps are those of the notebooks label_1_sheets, label_2_collect and label_3_reconcile: draw and assign, rebuild
the windows against their saved prompts, render one page per person, read the exports, reconcile, and write the files
that data engineering reads. The run is the one of test_traj_windows_pipeline: 4 windows whose answers are "unclear"
at T1, "yes" at T2 and "no" elsewhere; the second window of stream 2 starts with 2 context steps.
"""
import json
import re
from pathlib import Path

import pandas as pd

from nep_traj_analysis.human.assign import assign_items, items_by_labeller
from nep_traj_analysis.human.collect import all_labels
from nep_traj_analysis.human.draw import draw_items, step_frame
from nep_traj_analysis.human.responses import FORMAT, read_responses
from nep_traj_analysis.human.sheet import (form_fields, labelling_rules, make_sheet_id, render_sheet, window_inputs,
                                           window_view)
from nep_traj_analysis.prompts import load_prompt
from nep_traj_analysis.reconcile.agreement import krippendorff_alpha, vote_counts
from nep_traj_analysis.reconcile.export import de_tables, step_table
from nep_traj_analysis.reconcile.rules import CONTESTED, PEOPLE, TOO_FEW, WITH_LLM, ReconcileConfig, reconcile
from nep_traj_analysis.run_files import read_csv, write_csv
from nep_traj_analysis.windows.answers_v3 import cut_label
from nep_traj_analysis.windows.render import render_window
from nep_traj_analysis.windows.stages import run_annotate, run_prepare, window_paths
from test_traj_windows_pipeline import CONFIG_V3, answer_v3, make_config
from traj_helpers import FakeClient

RUN = "test_v3"
SHARES = {RUN: 1.0, "L1": 1.0, "L2": 1.0, "L3": 1.0, "L4": 1.0}


def test_a_batch_from_a_run_to_the_labels_for_data_engineering(tmp_path: Path) -> None:
    config = make_config(tmp_path, CONFIG_V3, run_id=RUN, exclude_runs=[])
    run_prepare(config)
    run_annotate(config, client=FakeClient(answer_v3))
    raw = window_paths(config).raw_dir
    llm = read_csv(raw / "labels.csv").astype({"t": int})
    spec = load_prompt("trajectory_v3")
    fields = form_fields(spec.schema)
    names = [f["name"] for f in fields]

    # Notebook 1: the whole run is drawn (context steps are left out), and everyone labels all of it.
    windows = read_csv(raw / "windows.csv")
    items = draw_items(step_frame({RUN: llm}), windows, min_steps=26, seed=5)
    assert len(items) == 26 and items["window_id"].nunique() == 4
    assignment = assign_items(items, SHARES, 5, "whole_windows", seed=5)
    own = {code: ids for code, ids in items_by_labeller(assignment).items() if code != RUN}

    shown, by_id = read_csv(raw / "steps.csv").astype({"t": int}), windows.set_index("window_id")
    states = pd.read_parquet(tmp_path / "clean" / "states.parquet")
    views, neutral = {}, {}
    for i, window_id in enumerate(items["window_id"].unique(), start=1):
        window = by_id.loc[window_id]
        texts_by_pos = states[states["stream_id"] == int(window["stream_id"])].set_index("pos")["text"]
        texts, step_views = window_inputs(texts_by_pos, int(window["first_pos"]), int(window["last_pos"]),
                                          shown[shown["window_id"] == window_id])
        assert render_window(spec, texts, step_views) == (raw / "prompts" / f"{window_id}.txt").read_bytes().decode()
        neutral[window_id] = f"W{i:02d}"
        views[neutral[window_id]] = window_view(texts, step_views, items.loc[items["window_id"] == window_id, "t"].tolist(),
                                                window["family"])
    sheet_id = make_sheet_id("test", items.to_csv(index=False), spec.sha256, assignment.to_csv(index=False))
    on_page = {r["item_id"]: {"item_id": r["item_id"], "window": neutral[r["window_id"]], "target": int(r["t"])}
               for r in items.to_dict("records")}
    page = render_sheet(sheet_id, "L1", fields, views, [on_page[i] for i in own["L1"]], labelling_rules(spec.system))
    data = json.loads(re.search(r'id="sheet-data">(.*?)</script>', page, re.S).group(1))
    assert data["labeller"] == "L1" and [item["item_id"] for item in data["items"]] == own["L1"]
    assert not any(window_id in page for window_id in by_id.index)   # blind: no window IDs on the page

    # L1 and L2 answer, L3 sends nothing, and L4 is listed as not taking part. L1 and L2 repeat the LLM's labels, except on the three steps it calls "yes":
    # a tie that the LLM's vote settles, a step that L2 skips, and a step that people settle against the LLM.
    model = items[["item_id", "window_id", "t"]].merge(llm, on=["window_id", "t"], validate="one_to_one")
    tie, skip, against = model.loc[model["intent_change"] == "yes", "item_id"]
    folder = tmp_path / "responses"
    folder.mkdir()
    for code in ("L1", "L2"):
        rows = [{**{n: r[n] for n in names}, "item_id": r["item_id"], "skipped": False, "rules_do_not_settle": False}
                for r in model.to_dict("records")]
        for row in rows:
            if row["item_id"] == against or (row["item_id"] == tie and code == "L2"):
                row["intent_change"] = "no"
            if row["item_id"] == skip and code == "L2":
                row["skipped"] = True
        export = {"format": FORMAT, "sheet_id": sheet_id, "labeller": code, "fields": names, "items": rows,
                  "exported_utc": "2026-12-18T10:00:00Z"}
        (folder / f"{code}.json").write_text(json.dumps(export), encoding="utf-8")

    # Notebook 2: one table of every labeller's labels, through a file.
    answers, summary = read_responses(folder, sheet_id, own, fields, skipped=["L4"])
    assert summary[["labelled", "skipped", "not answered"]].values.tolist() == [[26, 0, 0], [25, 1, 0], [0, 0, 26],
                                                                              [0, 26, 0]]
    write_csv(tmp_path / "all_labels.csv",
              all_labels(items, assignment, {RUN: llm}, answers, names, cut_label, spec.sha256))

    # Notebook 3 reads only that file.
    labels = read_csv(tmp_path / "all_labels.csv")
    assert len(labels) == 5 * 26
    rule = ReconcileConfig("human_majority", min_human_votes=2, min_agreement=0.66, min_alpha=0.5, target_labels=20)
    steps = reconcile(labels, ["cut", "intent_change", "file_identity", "edit_kind"], rule).set_index("item_id")
    assert steps.loc[tie, ["cut", "outcome"]].tolist() == ["yes", WITH_LLM]
    assert steps.loc[skip, ["cut", "outcome", "people_skipped"]].tolist() == ["", TOO_FEW, 2]
    assert steps.loc[against, ["cut", "outcome"]].tolist() == ["no", PEOPLE]
    assert CONTESTED not in set(steps["outcome"])
    assert steps["good"].sum() == 26 - 3 - 1                         # 3 settled as "unclear", 1 with too few votes
    people = labels[(labels["kind"] == "human") & (labels["status"] == "labelled")]
    assert 0.5 < krippendorff_alpha(vote_counts(people, "cut")) < 1   # one disagreement in 25 shared steps

    shown_steps = step_table(labels, steps.reset_index())                # the table that may be committed
    ids = set(llm["source_key"]) | set(llm["target_key"]) | set(llm["window_id"]) | set(llm["evidence"])
    assert len(shown_steps) == 26 and not ids & set(shown_steps.astype(str).to_numpy().ravel())

    out, out_windows = de_tables(steps.reset_index(), "test")
    assert len(out) == 25 and set(out["window_id"]) == set(out_windows["window_id"])
    labelled = llm[~llm["is_context"].astype(bool)]
    joined = out.merge(labelled, on=["source_key", "target_key"], validate="one_to_one")   # the keys DE joins on
    assert len(joined) == 25 and (joined["cut_x"] != joined["cut_y"]).sum() == 1      # only the step people changed
