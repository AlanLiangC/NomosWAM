"""Only a completed, matched development evaluation can authorize the full run."""

import math

import torch

from nomoswam.config import read
from nomoswam.evaluation.metrics import interval
from nomoswam.orchestration import store

from .rt_pairs import ROOT, arm_id, compare, panel, path
from .rt_wam import REFERENCE, REPLAN, file_sha256
from .rt_wam_data import partition, split
from .rt_wam_train import location, settings


def compare_release(root, arm):
    original = arm_id(REFERENCE, REPLAN)
    diffs = {}
    by_suite = {}
    for case in panel(True):
        task, suite, _ = case
        a, b = (read(path(root / model, case)) for model in (original, arm))
        if a["identity"] != b["identity"] or a["limit"] != b["limit"]:
            raise ValueError("Mismatched policy comparison")
        for row in (a, b):
            calls = row["latency_ms"]
            if len(calls) != math.ceil(row["steps"] / REPLAN) or not all(
                math.isfinite(t) and t > 0 for t in calls
            ):
                raise ValueError("Incomplete WAM control trace")
        delta = int(b["success"]) - int(a["success"])
        diffs.setdefault(task, []).append(delta)
        by_suite[suite] = by_suite.get(suite, 0) + delta
    d = [x for v in diffs.values() for x in v]
    return {
        "wins": d.count(1),
        "losses": d.count(-1),
        "net": sum(d),
        "suites": by_suite,
        "ci": interval([sum(v) / len(v) for v in diffs.values()]),
    }


def gate(doc, cfg):
    pilot = settings(True)
    if settings(False) != cfg:
        raise ValueError("Full recipe changed")
    folder = location(pilot)
    run = read(folder / "config.json")
    progress = read(folder / "progress.json")
    validation = read(folder / "heldout.json")
    ckpt = progress["id"]
    meta, export = store.models()[ckpt]
    _, steps = partition(split(doc, pilot), pilot)
    if (
        any(run[k] != v for k, v in pilot.items())
        or not run["manifest"] == progress["manifest"] == doc["hash"] == validation["manifest"]
        or progress != meta
        or read(folder / "selection.json") != {"id": ckpt}
        or validation["checkpoint"] != ckpt
        or validation["episodes"] != len(doc["validation"])
        or progress["experiment"] != pilot["name"]
        or not progress["step"] == progress["total"] == steps * pilot["epochs"]
        or not validation["gradient"]["active_batches"]
        or not 0 < validation["gradient"]["weighted_semantic_to_action_grad"] < math.inf
    ):
        raise ValueError("Unverified pilot or missing semantic gradient")
    state = torch.load(folder / "resume.pt", map_location="cpu", mmap=True, weights_only=True)
    params = torch.load(export / "policy.pt", map_location="cpu", weights_only=True)
    expected = {k.removeprefix("policy."): v for k, v in state["ema"].items() if k.startswith("policy.")}
    if (
        state["step"] != progress["step"]
        or state["config"] != pilot
        or state["manifest"] != doc["hash"]
        or not params
        or params.keys() != expected.keys()
        or not all(torch.equal(params[k], v) for k, v in expected.items())
    ):
        raise ValueError("Adapter does not equal the final EMA")
    spec = cfg["panel"]
    root = ROOT / str(spec["seed"])
    arm = arm_id(ckpt, REPLAN)
    result = compare(root, arm, spec)
    raw = compare(root, arm_id(REFERENCE, REPLAN), spec)
    delta = compare_release(root, arm)
    if not result["passed"] or delta["net"] < -spec["max_drop_from_release"]:
        raise RuntimeError(f"Outside development tolerances: {result['overall']}, {delta}")
    return {
        "checkpoint": ckpt,
        "pilot_sha256": file_sha256(export / "policy.pt"),
        "manifest": doc["hash"],
        "panel": spec,
        "vs_small": result["overall"],
        "release_vs_small": raw["overall"],
        "suites": result["suites"],
        "vs_release": delta,
        "heldout": validation,
        "passed": True,
    }
