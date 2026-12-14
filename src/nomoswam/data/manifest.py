"""Episode-level, nested annotation budgets. No action read is needed to split."""

import hashlib
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from nomoswam.config import BENCH, DATA, RT, RUNS, TRAIN, atomic, digest, read


def tasks(bench):
    if bench == "robotwin":
        return sorted(p.stem for p in (RT / "description/task_instruction").glob("*.json"))
    return [f"{suite}/{i}" for suite in BENCH[bench]["suites"] for i in range(10)]


def location(bench, suite):
    if bench == "robotwin":
        return DATA / "robotwin2.0/robotwin2.0"
    return DATA / f"libero_mujoco3.3.2/{suite}_no_noops_lerobot"


def file_of(ep, camera=None):
    i = ep["id"]
    name = f"episode_{i:06d}"
    chunk = f"chunk-{i // 1000:03d}"
    root = location(ep["bench"], ep["suite"])
    if camera is None:
        return root / "data" / chunk / (name + ".parquet")
    return root / "videos" / chunk / ("observation.images." + camera) / (name + ".mp4")


def templates(task):
    data = read(RT / f"description/task_instruction/{task}.json")
    return [
        re.compile(
            "".join(".+?" if s.startswith("{") else re.escape(s) for s in re.split(r"(\{[^}]+\})", t)),
            re.IGNORECASE,
        )
        for t in data["seen"]
    ]


def scan(bench):
    result = []
    names = tasks(bench)
    rt = bench == "robotwin"
    if rt:
        if len(names) != 50:
            raise ValueError("Expected 50 RoboTwin instruction templates")
        rules = {k: templates(k) for k in names}
    for suite in ["robotwin"] if rt else BENCH[bench]["suites"]:
        root = location(bench, suite)
        info = read(root / "meta/info.json")
        if (info["codebase_version"], info["fps"], info["chunks_size"]) != (
            "v2.1",
            BENCH[bench]["fps"],
            1000,
        ):
            raise ValueError(f"Unexpected LeRobot version or layout in {root}")
        if not rt:
            lookup = {}
            with (root / "meta/tasks.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    lookup[row["task"]] = f"{suite}/{row['task_index']}"
        start = len(result)
        with (root / "meta/episodes.jsonl").open() as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                if row["episode_index"] != idx or row["length"] < 33:
                    raise ValueError(f"Invalid episode {suite}/{idx}")
                descriptions = row["tasks"]
                if rt:
                    # This release stores language variants as task_index. Check every block.
                    task = names[idx // 550]
                    if not any(r.fullmatch(t) for t in descriptions for r in rules[task]):
                        raise ValueError(f"RoboTwin template mismatch at {idx}: {task}")
                else:
                    task = lookup[descriptions[0]]
                result.append(
                    {
                        "bench": bench,
                        "suite": suite,
                        "task": task,
                        "id": idx,
                        "length": row["length"],
                        "instruction": descriptions[0],
                    }
                )
        if len(result) - start != info["total_episodes"]:
            raise ValueError(f"Missing episodes in {root}")
    if set(names) != {e["task"] for e in result}:
        raise ValueError("Incomplete task coverage")
    return result


def split(episodes, pct, val_per_task, seed):
    groups = defaultdict(list)
    for e in episodes:
        groups[e["task"]].append(e)
    count = {k: len(v) * pct // 100 for k, v in groups.items()}
    left = (len(episodes) * pct + 50) // 100 - sum(count.values())
    for k in sorted(groups, key=lambda k: (-(len(groups[k]) * pct % 100), k))[:left]:
        count[k] += 1
    out = {"train": [], "validation": [], "unlabelled": []}
    for k in sorted(groups):
        rows = groups[k][:]
        random.Random(f"{seed}/{k}").shuffle(rows)
        n = count[k]
        if n <= val_per_task:
            raise ValueError(f"Insufficient labelled episodes for {k}")
        out["validation"].extend(rows[:val_per_task])
        out["train"].extend(rows[val_per_task:n])
        out["unlabelled"].extend(rows[n:])
    return out


def statistics(episodes):
    import numpy as np
    import pyarrow.parquet as pq

    def load(e):
        tab = pq.read_table(file_of(e), columns=["action", "observation.state"], use_threads=False)
        if len(tab) != e["length"]:
            raise ValueError(f"Wrong length: {file_of(e)}")
        return {
            k: np.asarray(tab[c].combine_chunks().values).reshape(len(tab), -1)
            for k, c in (("action", "action"), ("state", "observation.state"))
        }

    stats = {}
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(load, episodes))
    for k in ("action", "state"):
        x = np.concatenate([r[k] for r in rows]).astype(np.float64)
        if not np.isfinite(x).all() or x.shape[1] != BENCH[episodes[0]["bench"]][k + "_dim"]:
            raise ValueError(f"Invalid {k}")
        stats[k] = {op: getattr(x, op)(axis=0).tolist() for op in ("min", "max", "mean", "std")}
    return stats


def manifest_file(bench, pct):
    return RUNS / "data" / f"{bench}_{pct}pct.json"


def prepare(bench):
    eps = scan(bench)
    for p in TRAIN["budgets"]:
        partitions = split(eps, p, BENCH[bench]["validation_per_task"], TRAIN["split_seed"])
        doc = dict(
            benchmark=bench,
            percent=p,
            seed=TRAIN["split_seed"],
            dataset=DATA.name,
            stats=statistics(partitions["train"]),
            **partitions,
        )
        doc["hash"] = digest(doc)
        atomic(manifest_file(bench, p), doc)
        print(bench, p, {k: len(v) for k, v in partitions.items()}, doc["hash"][:10], flush=True)


def load_manifest(bench, pct):
    doc = read(manifest_file(bench, pct))
    expected = doc.pop("hash")
    if (
        digest(doc) != expected
        or doc["dataset"] != DATA.name
        or doc["benchmark"] != bench
        or doc["percent"] != pct
    ):
        raise ValueError("Data manifest corrupted or incompatible. Run nomos prepare again.")
    doc["hash"] = expected
    return doc


def task_labels(bench):
    if bench == "robotwin":
        return {t: t.replace("_", " ") for t in tasks(bench)}
    result = {}
    for suite in BENCH[bench]["suites"]:
        file = location(bench, suite) / "meta/tasks.jsonl"
        if not file.exists():
            continue
        for r in map(json.loads, file.read_text().splitlines()):
            result[f"{suite}/{r['task_index']}"] = r["task"]
    return result


def check_partitions(docs):
    """Verify disjoint episodes and nesting at every budget, including an empty U at 100%."""

    def keys(doc, split):
        return {(e["suite"], e["id"]) for e in doc[split]}

    def all_keys(doc):
        flat = doc["train"] + doc["validation"] + doc["unlabelled"]
        merged = keys(doc, "train") | keys(doc, "validation") | keys(doc, "unlabelled")
        if len(merged) != len(flat):
            raise ValueError(f"Overlapping episode groups in {bench}")
        return merged

    bench = docs[0]["benchmark"]
    universe = all_keys(docs[0])
    prev = set()
    for doc in docs:
        train = keys(doc, "train")
        if (
            all_keys(doc) != universe
            or keys(doc, "validation") != keys(docs[0], "validation")
            or not prev <= train
            or (doc["percent"] == 100 and doc["unlabelled"])
            or len(train) + len(doc["validation"]) != (len(universe) * doc["percent"] + 50) // 100
        ):
            raise ValueError(f"Non-nested budgets for {bench}")
        prev = train


def audit(bench):
    """Check nested manifests and prompt caches without reading actions."""
    from nomoswam.config import PROMPT, RUNTIME

    docs = [load_manifest(bench, p) for p in sorted(TRAIN["budgets"])]
    check_partitions(docs)
    lo = docs[0]
    episodes = lo["train"] + lo["validation"] + lo["unlabelled"]
    prompts = {PROMPT.format(task=e["instruction"]) for e in episodes}

    def check(ep):
        return all(file_of(ep, c).is_file() for c in [None, *BENCH[bench]["cameras"]])

    def exists(prompt):
        key = hashlib.sha256(prompt.encode()).hexdigest()
        return any(
            (folder / bench / f"{key}.t5_len128.wan22ti2v5b.pt").is_file()
            for folder in [DATA / "text_embeds_cache", RUNTIME / "text"]
        )

    with ThreadPoolExecutor(12) as pool:
        return {
            "episodes": len(episodes),
            "prompts": len(prompts),
            "missing_data_or_views": sum(not ok for ok in pool.map(check, episodes)),
            "missing_text": sum(not ok for ok in pool.map(exists, prompts)),
        }
