"""Start or resume the selected full RoboTwin evaluation in the shared Web ledger."""

from nomoswam.config import BENCH, EVAL, RUNS, atomic, config, read
from nomoswam.data.manifest import tasks
from nomoswam.orchestration import dispatch, store


def main():
    cfg = config("experiment/robotwin_wam")
    folder = RUNS / "experiments" / cfg["name"]
    selected = read(folder / "selection.json")["id"]
    meta, _ = store.models()[selected]
    if (
        meta != read(folder / "progress.json")
        or meta["step"] != meta["total"]
        or meta["wam_policy"]["release"] != cfg["release"]
        or selected != read(folder / "heldout.json")["checkpoint"]
    ):
        raise ValueError("Expected the fully validated final EMA")
    protocol = EVAL["robotwin"]
    cases = [[s, t] for s in BENCH["robotwin"]["suites"] for t in tasks("robotwin")]
    expected = {
        "checkpoints": [selected],
        "preset": "full",
        "benchmark": "robotwin",
        "seed": 42,
        "instruction": "unseen",
        "cases": cases,
        "trials": protocol["full_trials"],
        "total": len(cases) * protocol["full_trials"],
        "video_stride": protocol["full_video_stride"],
    }
    ledger = folder / "full.json"
    # Reopening the console or checking a live job should return immediately.
    # A stale 'running' row with a free lease needs recovery below.
    if ledger.exists() and (existing := read(ledger).get(selected)):
        with store.lease(False) as acquired:
            current = store.job(existing)
            if any(current.get(k) != v for k, v in expected.items()):
                raise ValueError("Existing job uses another protocol")
            if not acquired and current["state"] == "running":
                print(existing, selected, "running", current["done"], "/", current["total"])
                return
    # One scheduling owner. Web restarts do not interrupt a standalone run.
    with store.lease():
        store.recover()
        previous = read(ledger) if ledger.exists() else {}
        matching = [j for j in store.jobs(-1) if all(j.get(k) == v for k, v in expected.items())]
        if selected in previous:
            job = store.job(previous[selected])
            if job not in matching:
                raise ValueError("Existing job uses another protocol")
        elif matching:
            job = matching[0]
        else:
            job = store.submit([selected], preset="full", seed=42, instruction="unseen")
        jid = job["id"]
        atomic(ledger, {**previous, selected: jid})
        print(jid, selected, job["state"], job["done"], "/", job["total"], flush=True)
        if job["state"] == "failed":
            store.transition(jid, "retry")
        if job["state"] == "cancelled":
            raise RuntimeError("Cancelled in the Web console. Use its retry control to resume.")
        dispatch.run(jid)
        result = store.job(jid)
        if result["state"] != "completed":
            raise RuntimeError(result["error"] or result["state"])
        print(read(RUNS / "evaluations" / jid / "summary.json")["models"], flush=True)


if __name__ == "__main__":
    main()
