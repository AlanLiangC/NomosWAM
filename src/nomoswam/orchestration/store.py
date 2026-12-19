"""Single-host job ledger. All public identifiers are generated or allowlisted."""

import fcntl
import json
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager

from nomoswam.config import BENCH, EVAL, RUNS, read
from nomoswam.data.manifest import tasks


def models():
    result = {}
    for path in (RUNS / "experiments").glob("*/checkpoints/*/meta.json"):
        if (path.parent / "policy.pt").is_file():
            meta = read(path)
            result[meta["id"]] = (meta, path.parent)
    return result


def db():
    RUNS.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(RUNS / "queue.db", timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS jobs(
      id TEXT PRIMARY KEY, created REAL, updated REAL, state TEXT, config TEXT,
      total INTEGER, done INTEGER DEFAULT 0, error TEXT DEFAULT '', current TEXT DEFAULT '')""")
    con.execute("""CREATE TABLE IF NOT EXISTS episodes(
      id TEXT PRIMARY KEY, job TEXT, idx INTEGER, payload TEXT, UNIQUE(job,idx))""")
    return con


def decode(row):
    if not row:
        raise KeyError("Unknown evaluation")
    out = dict(row)
    out.update(json.loads(out.pop("config")))
    if out["benchmark"] == "libero":
        # Pre-versioned jobs were rendered at 256. Retries must keep that protocol.
        out.setdefault("render_size", 256)
        out.setdefault("video_stride", 1)
    return out


def job(job_id):
    with closing(db()) as con:
        return decode(con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


def jobs(limit=200):
    with closing(db()) as con:
        return [
            decode(r) for r in con.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,))
        ]


def update(job_id, **kw):
    assert set(kw) <= {"state", "error", "current"}
    with closing(db()) as con:
        kw["updated"] = time.time()
        con.execute(
            f"UPDATE jobs SET {','.join(k + '=?' for k in kw)} WHERE id=?", [*kw.values(), job_id]
        )


def transition(job_id, action):
    src, dst = {
        "cancel": (("queued", "running"), "cancelled"),
        "retry": (("cancelled", "failed"), "queued"),
    }[action]
    with closing(db()) as con:
        row = con.execute(
            "UPDATE jobs SET state=?,updated=?,error='',current='' WHERE id=? AND state IN (?,?)",
            (dst, time.time(), job_id, *src),
        )
        if row.rowcount != 1:
            raise ValueError("Invalid job state transition")
    return job(job_id)


def submit(
    checkpoints,
    preset="custom",
    suites=None,
    selected=None,
    trials=1,
    seed=42,
    instruction="unseen",
    auto=False,
    reference=None,
):
    reg = models()
    if not 1 <= len(checkpoints) <= 2 or any(c not in reg for c in checkpoints):
        raise ValueError("Select one or two registered checkpoints")
    bench = reg[checkpoints[0]][0]["benchmark"]
    if any(reg[c][0]["benchmark"] != bench for c in checkpoints):
        raise ValueError("Incompatible robot embodiments")
    if (
        preset not in {"custom", "dev", "full"}
        or instruction not in {"seen", "unseen"}
        or not 0 <= seed <= 9999
    ):
        raise ValueError("Unknown evaluation protocol")
    all_tasks = tasks(bench)
    valid = BENCH[bench]["suites"]
    if preset in ("dev", "full"):
        trials = EVAL[bench]["full_trials"] if preset == "full" else EVAL["dev_trials"]
        suites, selected = valid, all_tasks
    suites = list(dict.fromkeys(suites or valid))
    selected = list(dict.fromkeys(selected or all_tasks))
    if not set(suites) <= set(valid) or not set(selected) <= set(all_tasks):
        raise ValueError("Unknown suite or task")
    if not 1 <= trials <= EVAL[bench]["full_trials"]:
        raise ValueError("Invalid number of trials")
    cases = [(s, t) for s in suites for t in selected if bench == "robotwin" or t.startswith(s + "/")]
    if not cases:
        raise ValueError("No tasks in selected suite")
    config = {
        "checkpoints": checkpoints,
        "benchmark": bench,
        "cases": cases,
        "trials": trials,
        "seed": seed,
        "preset": preset,
        "instruction": instruction,
        "auto": auto,
    }
    if bench == "libero":
        semantic = all(reg[c][0].get("variant") == "Semantic" for c in checkpoints)
        config.update(
            render_size=EVAL[bench]["render_size"],
            video_stride=EVAL[bench]["full_video_stride"] if semantic and preset == "full" else 1,
        )
    elif all(reg[c][0].get("variant") == "Semantic" for c in checkpoints):
        config["video_stride"] = EVAL[bench]["full_video_stride"] if preset == "full" else 1
    if reference is not None:
        original = job(reference)
        if (
            bench != "libero"
            or preset != "full"
            or len(checkpoints) != 1
            or len(original["checkpoints"]) != 1
            or original["state"] != "completed"
            or original["cases"] != [list(c) for c in cases]
            or original["done"] != len(cases) * trials
            or any(
                original[k] != config[k]
                for k in (
                    "benchmark",
                    "trials",
                    "preset",
                    "instruction",
                    "seed",
                    "render_size",
                    "video_stride",
                )
            )
        ):
            raise ValueError("Reference protocol does not match the LIBERO ablation")
        config["reference"] = reference
    jid = uuid.uuid4().hex[:16]
    with closing(db()) as con:
        con.execute(
            "INSERT INTO jobs(id,created,updated,state,config,total) VALUES(?,?,?,?,?,?)",
            (
                jid,
                time.time(),
                time.time(),
                "queued",
                json.dumps(config),
                len(cases) * trials * len(checkpoints),
            ),
        )
    return job(jid)


def episodes(jid):
    with closing(db()) as con:
        return [
            json.loads(r[0])
            for r in con.execute("SELECT payload FROM episodes WHERE job=? ORDER BY idx", (jid,))
        ]


def recent_rate(jid):
    """Measure completed rollouts in insertion order, independent of task indexes."""
    with closing(db()) as con:
        rows = con.execute(
            """SELECT json_extract(payload, '$.completed') FROM episodes
            WHERE job=? ORDER BY rowid DESC LIMIT 120""",
            (jid,),
        )
        times = [t for (t,) in rows if t is not None]
    if len(times) < 16 or max(times) <= min(times):
        return None
    return round((len(times) - 1) / (max(times) - min(times)), 2)


def pair(eid):
    with closing(db()) as con:
        r = con.execute("SELECT job,idx FROM episodes WHERE id=?", (eid,)).fetchone()
        if not r:
            raise KeyError("Unknown episode")
        jid, idx = r
        n = len(job(jid)["checkpoints"])
        start = idx - idx % n
        return [
            json.loads(row[0])
            for row in con.execute(
                "SELECT payload FROM episodes WHERE job=? AND idx>=? AND idx<? ORDER BY idx",
                (jid, start, start + n),
            )
        ]


def episode_page(jid, success, offset, limit):
    where = "job=?"
    args = [jid]
    if success is not None:
        where += " AND json_extract(payload,'$.success')=?"
        args.append(int(success))
    with closing(db()) as con:
        count = con.execute(f"SELECT count(*) FROM episodes WHERE {where}", args).fetchone()[0]
        cur = con.execute(
            f"SELECT payload FROM episodes WHERE {where} ORDER BY idx DESC LIMIT ? OFFSET ?",
            [*args, limit, offset],
        )
        return {"count": count, "rows": [json.loads(row[0]) for row in cur]}


def record(jid, idx, payload):
    # A fast rollout can finish on dozens of lanes at once. Give them a
    # single writer on the project volume, before opening a DB transaction.
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    RUNS.mkdir(exist_ok=True, parents=True)
    with (RUNS / "episodes.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for attempt in range(3):
            try:
                with closing(db()) as con:
                    con.execute("BEGIN IMMEDIATE")
                    cur = con.execute(
                        "INSERT OR IGNORE INTO episodes VALUES(?,?,?,?)",
                        (payload["id"], jid, idx, encoded),
                    )
                    if cur.rowcount:
                        con.execute(
                            "UPDATE jobs SET done=done+1,updated=? WHERE id=?", (time.time(), jid)
                        )
                    con.commit()
                return
            except sqlite3.OperationalError as exc:
                code = getattr(exc, "sqlite_errorcode", 0) & 255
                if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or attempt == 2:
                    raise
                time.sleep(0.05 * 2**attempt)


def ep_dir(eid, live=False):
    with closing(db()) as con:
        if not live:
            r = con.execute("SELECT job FROM episodes WHERE id=?", (eid,)).fetchone()
            if r:
                return RUNS / "evaluations" / r[0] / eid
        else:
            r = con.execute("SELECT id FROM jobs WHERE id=? AND state='running'", (eid,)).fetchone()
            if r:
                return RUNS / "evaluations" / r[0]
    raise KeyError("Unknown episode")


@contextmanager
def lease(block=True):
    """Shared by the training supervisor and the local Web/CLI dispatcher."""
    RUNS.mkdir(exist_ok=True, parents=True)
    with (RUNS / "gpus.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def queued():
    with closing(db()) as con:
        return [r[0] for r in con.execute("SELECT id FROM jobs WHERE state='queued' ORDER BY created")]


def recover():
    # Only legal while holding the global GPU lease.
    with closing(db()) as con:
        con.execute("UPDATE jobs SET state='queued',current='' WHERE state='running'")


def claim(jid):
    with closing(db()) as con:
        return (
            con.execute(
                "UPDATE jobs SET state='running',current=?,updated=? WHERE id=? AND state='queued'",
                ("加载模型与仿真环境", time.time(), jid),
            ).rowcount
            == 1
        )


def finish(jid, state, error=""):
    with closing(db()) as con:
        con.execute(
            "UPDATE jobs SET state=?,error=?,current='',updated=? WHERE id=? AND state='running'",
            (state, error, time.time(), jid),
        )
