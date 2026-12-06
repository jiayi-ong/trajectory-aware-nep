"""Independent check of an export against nep_eval spec 6.1-6.2 (written from the spec, not their code). Counts only."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

ex = Path(sys.argv[1])
man = dict(l.split(": ", 1) for l in (ex / "manifest.yaml").read_text(encoding="utf-8").splitlines() if not l.startswith(" ") and ": " in l)
assert all(k in man for k in ("dataset_name", "dataset_version", "normalization")), "manifest keys"
errors, seen, dev_splits, splits, n_steps, sizes = Counter(), set(), defaultdict(set), Counter(), 0, []
REQ = ("trajectory_id", "developer_id", "work_id", "split", "language", "metadata", "steps")
for line in open(ex / "trajectories.jsonl", encoding="utf-8"):
    r = json.loads(line)
    errors["missing field"] += any(k not in r for k in REQ)
    errors["trajectory_id not str"] += not isinstance(r["trajectory_id"], str)
    errors["duplicate id"] += r["trajectory_id"] in seen
    seen.add(r["trajectory_id"])
    errors["bad split"] += r["split"] not in ("train", "validation", "test")
    st = r["steps"]
    errors["< 2 steps"] += len(st) < 2
    errors["step_index not 0..n-1"] += [s["step_index"] for s in st] != list(range(len(st)))
    errors["step missing key"] += any(k not in s for s in st for k in ("step_index", "files", "metadata"))
    errors["files != 1"] += any(len(s["files"]) != 1 for s in st)
    errors["file missing key"] += any(k not in s["files"][0] for s in st for k in ("file_id", "content", "cursor"))
    errors["content not str"] += any(not isinstance(s["files"][0]["content"], str) for s in st)
    errors["file_id changes"] += len({s["files"][0]["file_id"] for s in st}) != 1
    errors["timestamps out of order"] += any(a["metadata"]["timestamp"] > b["metadata"]["timestamp"] for a, b in zip(st, st[1:]))
    dev_splits[r["developer_id"]].add(r["split"])
    splits[r["split"]] += 1
    n_steps += len(st)
    sizes.append(len(line))
errors["developer in >1 split"] = sum(len(v) > 1 for v in dev_splits.values())
print("manifest:", man["dataset_name"], man["dataset_version"])
print("trajectories:", len(seen), "| steps:", n_steps, "| splits:", dict(splits))
print("violations:", {k: v for k, v in errors.items() if v} or "none")
sizes.sort()
print(f"file size: {(ex / 'trajectories.jsonl').stat().st_size / 1e6:.0f} MB | median line {sizes[len(sizes)//2]/1e3:.0f} KB | max line {sizes[-1]/1e6:.1f} MB")
