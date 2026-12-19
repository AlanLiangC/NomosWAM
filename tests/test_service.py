import pytest
from fastapi.testclient import TestClient

from nomoswam.config import atomic
from nomoswam.orchestration import dispatch, reports, store
from nomoswam.server import app


@pytest.fixture
def client(monkeypatch, tmp_path):
    for mod in (app, store, dispatch, reports):
        monkeypatch.setattr(mod, "RUNS", tmp_path)
    for cid, b in (("one", "libero"), ("two", "libero"), ("rt", "robotwin")):
        folder = tmp_path / "experiments" / cid / "checkpoints" / "s1-0"
        atomic(folder / "meta.json", {"id": cid, "benchmark": b})
        (folder / "policy.pt").touch()
    with TestClient(app.create_app(schedule=False)) as client:
        yield client


def test_protocol(client):
    def post(**params):
        return client.post("/api/evaluations", json=params)

    assert post(checkpoints=["one", "rt"]).status_code == 422
    assert post(checkpoints=["../x"]).status_code == 422
    assert post(checkpoints=["rt"], selected=["libero_spatial/0"]).status_code == 422
    assert post(checkpoints=["one"], selected=["libero_goal/0"], suites=["libero_10"]).status_code == 422
    assert post(checkpoints=["one"], trials=51).status_code == 422
    assert post(checkpoints=["rt"], preset="full").json()["total"] == 10000
    assert post(checkpoints=["one", "two"], preset="full").json()["total"] == 4000
    assert post(checkpoints=["one"], preset="dev").json()["total"] == 40
    assert post(checkpoints=["rt"], preset="dev").json()["total"] == 100
    assert client.get("/api/episodes/unknown/trace").status_code == 404
    assert (
        client.post(
            "/api/evaluations",
            json={"checkpoints": ["one"]},
            headers={"origin": "https://invalid.example"},
        ).status_code
        == 403
    )


def test_study_lists_only_registered_cells_and_no_missing_scores(client):
    panel = client.get("/api/ablations/libero").json()
    assert panel["eval_seed"] == 42
    assert "contrasts" not in panel
    assert len(panel["cells"]) == 9
    assert all(c["state"] == "pending" and "wins" not in c for c in panel["cells"])
    assert [c["weight"] for c in panel["cells"][:3]] == [0.05, 0, 0.05]


def test_ablation_reference_requires_a_completed_matching_protocol(client):
    from contextlib import closing

    ref = store.submit(["one"], preset="full", auto=True)
    with pytest.raises(ValueError, match="Reference protocol"):
        store.submit(["two"], preset="full", reference=ref["id"])
    with closing(store.db()) as db:
        db.execute("UPDATE jobs SET state='completed',done=total WHERE id=?", (ref["id"],))
    for opts in ({"preset": "dev"}, {"preset": "full", "seed": 73}):
        with pytest.raises(ValueError, match="Reference protocol"):
            store.submit(["two"], reference=ref["id"], **opts)
    j = store.submit(["two"], preset="full", reference=ref["id"])
    assert j["reference"] == ref["id"] and j["done"] == 0


def test_covered_rounds_wait_for_slow_tasks_and_keep_failures(client):
    job = store.submit(["rt"], preset="full")
    assert store.claim(job["id"])
    rows = [
        {"suite": s, "task": t, "arm": "A", "trial": i, "success": s == "demo_clean"}
        for i in range(3)
        for s, t in job["cases"]
    ]
    last = len(job["cases"]) - 1
    assert reports.covered_rounds(job, rows[1:])["n"] == 0
    assert reports.covered_rounds(job, rows[:100] + rows[101:])["rounds"] == 1
    assert reports.covered_rounds(job, rows)["successes"] == 150
    for i, row in enumerate(rows[: last + 2]):
        store.record(job["id"], i, dict(row, id=f"row-{i}"))
    data = client.get("/api/comparisons/" + job["id"]).json()["covered"]
    assert (data["rounds"], data["n"], data["successes"]) == (1, 100, 50)
    assert data["suites"]["demo_randomized"] == {"successes": 0, "n": 50}


def test_recovery_and_streaming(client, tmp_path):
    j = store.submit(["one"], selected=["libero_spatial/0"], trials=2)
    jid = j["id"]
    url = "/api/evaluations/" + jid
    with store.lease():
        with store.lease(False) as other:
            assert not other
        assert store.claim(jid)
        ep = {
            "id": jid + "-00000",
            "suite": "libero_spatial",
            "task": "libero_spatial/0",
            "arm": "A",
            "trial": 0,
            "success": False,
        }
        for _ in range(2):
            store.record(jid, 0, ep)
        store.recover()
    assert store.job(jid)["done"] == 1 and store.queued() == [jid]
    assert client.post(url + "/cancel", json={}).json()["state"] == "cancelled"
    store.finish(jid, "failed", "late error")
    assert store.job(jid)["state"] == "cancelled"
    assert client.post(url + "/retry", json={}).json()["state"] == "queued"
    assert client.get(url + "/episodes?success=false").json()["count"] == 1
    assert client.get("/api/comparisons/" + jid).json()["paired"]["count"] == 0
    directory = store.ep_dir(ep["id"])
    atomic(directory / "trace.json", {"actions": [[0, 1]]})
    (directory / "video.mp4").write_bytes(b"12345678")
    assert client.get("/api/episodes/" + ep["id"] + "/trace").json()["actions"] == [[0, 1]]
    part = client.get("/api/episodes/" + ep["id"] + "/stream", headers={"Range": "bytes=2-4"})
    assert part.status_code == 206 and part.content == b"345"


def test_pair_survives_failure_filter(client):
    j = store.submit(["one", "two"], selected=["libero_spatial/0"])
    for i, arm in enumerate("AB"):
        store.record(j["id"], i, {"id": arm, "arm": arm, "success": i == 0})
    result = client.get("/api/evaluations/" + j["id"] + "/episodes?success=false").json()
    assert [r["arm"] for r in result["rows"]] == ["B"]
    assert [r["arm"] for r in client.get("/api/episodes/B/pair").json()] == ["A", "B"]


def test_paired_seed_report(client, tmp_path):
    for variant, ckpt in [("B2", "one"), ("M1", "two")]:
        for seed in [17, 42]:
            folder = tmp_path / "experiments" / f"libero_10pct-{variant}-seed{seed}"
            atomic(
                folder / "config.json", {"manifest": "m", "protocol": "p", "totals": [1, 2], "batch": 64}
            )
            atomic(folder / "selection.json", {"id": ckpt})
            j = store.submit([ckpt], preset="full")
            atomic(folder / "full.json", {ckpt: j["id"]})
            # Model a two-case fixture using the same SQLite schema.
            from contextlib import closing

            with closing(store.db()) as conn:
                conn.execute("UPDATE jobs SET total=2 WHERE id=?", (j["id"],))
            store.claim(j["id"])
            for i in range(2):
                store.record(
                    j["id"],
                    i,
                    {
                        "id": j["id"] + str(i),
                        "suite": "s",
                        "task": str(i),
                        "trial": 0,
                        "arm": "A",
                        "success": variant == "M1",
                        "scene_seed": 42,
                        "instruction": "x",
                        "initial_hash": str(i),
                        "latency": [1.0],
                    },
                )
            store.finish(j["id"], "completed")
    result = reports.paired_experiment("libero_10pct", "B2", "M1", [17, 42])
    assert result["pooled"]["paired"]["count"] == 4
    assert result["pooled"]["paired"]["gain"] == 1
    assert result["pooled"]["paired"]["meets_targets"]


def test_read_only_probe_and_curve(client, tmp_path):
    root = tmp_path / "probes" / "one" / "s" / "t"
    atomic(
        root / "probe.json",
        {
            "scene": {"task": "t", "suite": "s"},
            "mode": "gradient",
            "direction_win": 1,
            "clips": [{"file": "ok.mp4"}, {"file": "../oops.mp4"}],
        },
    )
    (root / "ok.mp4").write_bytes(b"123456")
    data = client.get("/api/probes").json()
    assert data["by_checkpoint"]["one"]["direction_win"]["rate"] == 1.0
    url = "/api/probes/" + data["items"][0]["id"]
    assert client.get(url).json()["mode"] == "gradient"
    assert client.get(url + "/clips/0", headers={"Range": "bytes=1-3"}).content == b"234"
    assert client.get(url + "/clips/1").status_code == 404
    assert client.get(url + "/clips/-1").status_code == 404
    assert client.get("/api/probes/bogus").status_code == 404
    assert client.get("/api/experiments/bogus/efficiency").status_code == 404
    root = tmp_path / "experiments" / "one"
    atomic(root / "config.json", {})
    atomic(
        root / "efficiency.json",
        {
            "b": {"step": 2, "gpu_hours": 3, "success": 0.7},
            "a": {"step": 1, "gpu_hours": 1, "success": 0.5},
        },
    )
    result = client.get("/api/experiments/one/efficiency").json()
    assert result["targets"] == {"30": 3, "50": 3, "70": None}


def test_concurrent_episode_commits_are_idempotent(client):
    from concurrent.futures import ThreadPoolExecutor

    job = store.submit(["one"], selected=["libero_spatial/0"], trials=32)
    jid = job["id"]
    assert store.claim(jid)

    def write(i):
        store.record(jid, i, {"id": f"{jid}-{i:05d}", "trial": i})

    with ThreadPoolExecutor(16) as workers:
        list(workers.map(write, list(range(32)) * 2))
    assert store.job(jid)["done"] == 32
    assert sorted(r["trial"] for r in store.episodes(jid)) == list(range(32))


def test_busy_commit_retries_only_transient_sqlite_errors(client, monkeypatch):
    import sqlite3

    jid = store.submit(["one"], selected=["libero_spatial/0"])["id"]
    original = store.db
    codes = [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED]

    def flaky():
        if codes:
            exc = sqlite3.OperationalError("test")
            exc.sqlite_errorcode = codes.pop()
            raise exc
        return original()

    monkeypatch.setattr(store, "db", flaky)
    store.record(jid, 0, {"id": jid + "-00000"})
    assert store.job(jid)["done"] == 1
    codes.append(sqlite3.SQLITE_CORRUPT)
    with pytest.raises(sqlite3.OperationalError):
        store.record(jid, 0, {"id": jid + "-00000"})
