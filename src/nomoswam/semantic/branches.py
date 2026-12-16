"""Shared identity checks for the frozen LIBERO intervention set."""

import re

from nomoswam.config import RUNS, read

FROZEN = "semantic-branches-v1"
TRIALS = 6
MODES = ("open", "side", "resample")


def directory(name):
    if not re.fullmatch(r"semantic-branches-[A-Za-z0-9_-]+", name):
        raise ValueError("Expected a name such as semantic-branches-new")
    return RUNS / "reports" / name


def inventory(root, tasks, *, allow_partial=False):
    expected = {(t, i) for t in tasks for i in range(TRIALS)}
    records = {}
    proposers = set()
    for path in sorted(root.glob("*.npz")):
        row = read(path.with_suffix(".json"))
        task, i = row["task"], row["trial"]
        if (
            (task, i) not in expected
            or (task, i) in records
            or row["mode"] != MODES[i % len(MODES)]
            or row["seed"] != 3530000000 + 100 * tasks.index(task) + i
            or path.stem != f"{task.replace('/', '-')}-{i}"
        ):
            raise ValueError(f"Unexpected intervention at {path}")
        records[task, i] = (path, row)
        proposers.add(row["proposer"])
    if len(proposers) > 1:
        raise ValueError("Cannot combine interventions from different policies")
    if not allow_partial and records.keys() != expected:
        raise ValueError(f"Incomplete panel {root.name}, found {len(records)}/{len(expected)} pairs")
    return records, next(iter(proposers), None)
