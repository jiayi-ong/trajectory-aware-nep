"""The training notebooks executed headless on a small export and a tiny tokenizer.

The module-scoped fixture `prepared` runs 00_prepare_data once into a temporary
storage root. Every test asks for the fixture, so each test also runs alone.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unit"))

from notebooks import execute_notebook  # noqa: E402
from training_export import write_training_export  # noqa: E402
from train_fixtures import tiny_model_dir  # noqa: E402

pytestmark = pytest.mark.torch

REPO = Path(__file__).resolve().parents[2]
NOTEBOOKS = REPO / "training" / "notebooks"
STORAGE_LINE = 'STORAGE_ROOT = Path(os.environ.get("NEP_STORAGE_ROOT", "/content/drive/MyDrive/capstone_project/training"))'
CONFIG_LINE = 'FAMILY_CONFIG = REPO / f"training/configs/{FAMILY}.yaml"'
TOKENIZER_LINE = "TOKENIZER_PATH = None"


@dataclass(frozen=True)
class Prepared:
    storage: Path
    config_path: Path
    examples_dir: Path


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Prepared:
    root = tmp_path_factory.mktemp("training")
    storage = root / "storage"
    write_training_export(storage / "data" / "ci")
    tokenizer_dir = tiny_model_dir(root)

    text = (REPO / "training/configs/qwen.yaml").read_text(encoding="utf-8")
    text = text.replace('export_dir: "data/de-v2.0-dedb4b9b020f"', 'export_dir: "data/ci"')
    text = text.replace("validation_anchors: 500", "validation_anchors: 2")
    config_path = root / "family.yaml"
    config_path.write_text(text, encoding="utf-8")
    assert 'export_dir: "data/ci"' in text and "validation_anchors: 2" in text

    execute_notebook(NOTEBOOKS / "00_prepare_data.ipynb", {
        STORAGE_LINE: f"STORAGE_ROOT = Path({storage.as_posix()!r})",
        CONFIG_LINE: f"FAMILY_CONFIG = Path({config_path.as_posix()!r})",
        TOKENIZER_LINE: f"TOKENIZER_PATH = {tokenizer_dir.as_posix()!r}",
    })
    return Prepared(storage, config_path, storage / "qwen" / "examples")


def test_prepare_notebook_writes_the_example_table(prepared: Prepared) -> None:
    rows = pd.read_parquet(prepared.examples_dir / "examples.parquet")
    assert set(rows["arm"]) == {"A", "B"}
    for _, group in rows.groupby("split"):
        by_arm = {arm: set(g["example_id"]) for arm, g in group.groupby("arm")}
        assert by_arm["A"] == by_arm["B"]

    validation_ids = json.loads((prepared.examples_dir / "validation_ids.json").read_text(encoding="utf-8"))
    assert len(validation_ids) == 2  # drawn from 3 eligible anchors
    validation_rows = rows[rows["split"] == "validation"]
    assert validation_rows.groupby("example_id")["arm"].apply(lambda arms: sorted(arms)).tolist() == [["A", "B"]] * 2
    assert sorted(set(rows[rows["split"] == "validation"]["example_id"])) == validation_ids

    assert set(rows["split"]) == {"train", "validation"}  # the test split is never read
    assert not rows["trajectory_id"].isin(["e4"]).any()

    provenance = json.loads((prepared.examples_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["export_dir"] == "data/ci"
    assert provenance["retention_version"] == "retention_v1"
    assert provenance["rows"]["train"] == {"A": 12, "B": 12}
    assert provenance["exclusions"]["train"] == {"follow_up": 6}
    assert len(provenance["table_sha256"]) == 64
    assert (prepared.examples_dir / "exclusions.parquet").exists()


def test_label_check_notebook_shows_shares(prepared: Prepared) -> None:
    executed = execute_notebook(NOTEBOOKS / "01_label_check.ipynb", {
        STORAGE_LINE: f"STORAGE_ROOT = Path({prepared.storage.as_posix()!r})",
        CONFIG_LINE: f"FAMILY_CONFIG = Path({prepared.config_path.as_posix()!r})",
        "STOP_RULE_RAISES = True": "STOP_RULE_RAISES = False",
    })
    printed = "".join(
        output.get("text", "") for cell in executed.cells if cell.cell_type == "code" for output in cell.outputs)
    assert "differs" in printed and "unchanged_file" in printed and "blocks_dropped" in printed
    assert "Stop rule" in printed
    # The export has train anchors observed at h=4, so the oracle table is printed, not the fallback message.
    assert "no anchors observed at h=4" not in printed
    assert "edit F1 (h=1)" in printed and "B label" in printed
