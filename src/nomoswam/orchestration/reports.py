import itertools
import json
import math
from statistics import median

from nomoswam.config import RUNS, config, read
from nomoswam.evaluation.metrics import compare
from nomoswam.training.schedule import interval_end, suffix

from . import store


def runs():
    results = []
    for path in sorted((RUNS / "experiments").glob("*/config.json")):
        run = path.parent
        x = dict(id=run.name, **read(path))
        for name in ("status", "progress", "latest", "selection", "dev", "full"):
            file = run / f"{name}.json"
            if file.is_file():
                x[name] = read(file)
        points = run / "efficiency.json"
        if x.get("semantic_gate") and points.is_file():
            checks = (p for p in read(points).values() if p["stage"] == 1 and p.get("semantic"))
            latest = max(checks, key=lambda p: p["step"], default=None)
            if latest:
                x["semantic_check"] = {"step": latest["step"], **latest["semantic"]}
        compute = run / "compute.tsv"
        x["gpu_hours"] = (
            sum(float(y.split()[-1]) for y in compute.read_text().splitlines())
            if compute.exists()
            else None
        )
        results.append(x)
    return results


def metrics(name):
    if name not in {r["id"] for r in runs()}:
        raise KeyError("Unknown experiment")
    f = RUNS / "experiments" / name / "metrics.jsonl"
    out = []
    if f.exists():
        with f.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    out.append(json.loads(line))
    return out


def libero_ablation():
    """Small read-only overview. Show final contrasts only for the verified job set."""
    from nomoswam.semantic.ablation import recipe

    plan = config("experiment/libero_ablation")
    jobs = {j["id"]: j for j in store.jobs(-1)}
    cells = []
    for seed in plan["seeds"]:
        for arm in plan["arms"]:
            cfg = recipe(arm, seed)
            folder = RUNS / "experiments" / cfg["name"]
            status = read(folder / "status.json") if (folder / "status.json").exists() else {}
            cell = {
                "name": cfg["name"],
                "seed": seed,
                "arm": arm,
                "weight": cfg["semantic"],
                "tolerance": cfg["tolerance"],
                "state": status.get("state", "pending"),
            }
            if (folder / "latest.json").exists():
                current = read(folder / "latest.json")
                cell.update(step=current["step"], steps=current["total"])
            job = jobs.get(status.get("job"))
            if (
                job
                and len(job["checkpoints"]) == 1
                and job["checkpoints"][0].startswith(cfg["name"] + "-s")
            ):
                cell.update(job=job["id"], done=job["done"], total=job["total"], state=job["state"])
                if job["state"] == "completed":
                    report = read(RUNS / "evaluations" / job["id"] / "summary.json")
                    cell["wins"] = sum(round(r["success"] * r["n"]) for r in report["tasks"])
            cells.append(cell)
    result = {"cells": cells, "eval_seed": plan["eval_seed"]}
    file = RUNS / "reports/libero-ablation/report.json"
    if file.exists() and all(c["state"] == "completed" for c in cells):
        report = read(file)
        if report["plan"] == plan and all(
            (c["arm"], c["seed"], c["job"], c["wins"]) == (r["arm"], r["seed"], r["job"], r["successes"])
            for c, r in zip(cells, report["runs"], strict=True)
        ):
            result["contrasts"] = report["full_minus_control"]
    return result


def covered_rounds(job, rows):
    """A slow task must not disappear from the intermediate single-model score."""
    expected = {tuple(case) for case in job["cases"]}
    rounds = [{} for _ in range(job["trials"])]
    for row in rows:
        key = (row["suite"], row["task"])
        trial = row["trial"]
        if (
            row["arm"] != "A"
            or key not in expected
            or not 0 <= trial < len(rounds)
            or key in rounds[trial]
        ):
            raise ValueError("Unexpected episode in full RoboTwin evaluation")
        rounds[trial][key] = row["success"]
    suites = {s: {"successes": 0, "n": 0} for s, _ in job["cases"]}
    count = 0
    for group in rounds:
        if group.keys() != expected:
            break
        count += 1
        for (suite, _), won in group.items():
            suites[suite]["successes"] += int(won)
            suites[suite]["n"] += 1
    return {
        "rounds": count,
        "successes": sum(s["successes"] for s in suites.values()),
        "n": count * len(expected),
        "suites": suites,
    }


def summary(jid):
    j = store.job(jid)
    f = RUNS / "evaluations" / j["id"] / "summary.json"
    if j["state"] == "completed" and f.is_file():
        report = read(f)
        matched = f.parent / "matched" / "summary.json"
        if matched.is_file():
            report["matched"] = read(matched)
        return report
    rows = store.episodes(jid)
    result = compare(rows)
    if j["benchmark"] == "robotwin" and j["preset"] == "full" and len(j["checkpoints"]) == 1:
        result["covered"] = covered_rounds(j, rows)
    return result


def report(name):
    exps = [r for r in runs() if r["id"] == name or r["id"].startswith(name + "-")]
    if not exps:
        raise KeyError("Unknown experiment")
    jobs = {
        j["id"]: j
        for j in store.jobs(-1)
        if any(c.startswith(r["id"] + "-s") for r in exps for c in j["checkpoints"])
    }
    return {
        "experiments": exps,
        "evaluations": [{"job": j, "report": summary(i)} for i, j in jobs.items()],
    }


def paired_experiment(experiment, baseline, candidate, seeds, schedule=None, feedback_every=None):
    """Re-use completed, matched full protocols. Training seed is not a separate task."""
    if baseline == candidate or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Choose distinct variants and unique training seeds")
    pooled = []
    per_seed = {}
    reference = None
    for i, seed in enumerate(seeds):
        pair = []
        names = []
        for arm, variant in zip("AB", [baseline, candidate]):
            name = f"{experiment}-{variant}-seed{seed}" + suffix(
                experiment, variant, schedule, feedback_every if arm == "B" else None
            )
            run = RUNS / "experiments" / name
            selected = read(run / "selection.json")["id"]
            j = store.job(read(run / "full.json")[selected])
            cfg = read(run / "config.json")
            if j["state"] != "completed" or j["preset"] != "full" or j["checkpoints"] != [selected]:
                raise ValueError(
                    "Only completed full evaluations of selected checkpoints are comparable"
                )
            protocol = [cfg[k] for k in ("manifest", "protocol", "totals", "batch")]
            protocol += [j[k] for k in ("cases", "seed", "instruction", "trials")]
            protocol.append(j.get("render_size"))
            if reference is None:
                reference = protocol
            if protocol != reference:
                raise ValueError("Training or evaluation protocols differ")
            names.append(selected)
            pair.extend(
                dict(row, arm=arm, trial=row["trial"] + i * j["trials"])
                for row in store.episodes(j["id"])
            )
        stats = compare(pair)
        if stats["paired"]["count"] != j["total"]:
            raise ValueError("Unmatched scenes in completed runs")
        per_seed[seed] = dict(checkpoints=names, **stats)
        pooled.extend(pair)
    return {
        "experiment": experiment,
        "baseline": baseline,
        "candidate": candidate,
        "per_seed": per_seed,
        "pooled": compare(pooled),
    }


def curve(name):
    if "/" in name or name in {"", ".", ".."}:
        raise KeyError("Unknown experiment")
    root = RUNS / "experiments" / name
    if not (root / "config.json").exists():
        raise KeyError("Unknown experiment")
    path = root / "efficiency.json"
    points = [{"checkpoint": k, **v} for k, v in read(path).items()] if path.is_file() else []
    return sorted(points, key=lambda v: v["step"])


def milestones(points, cost="gpu_hours"):
    return {
        str(t): next(
            (
                b[cost]
                for a, b in itertools.pairwise(points)
                if min(a["success"], b["success"]) >= t / 100
            ),
            None,
        )
        for t in (30, 50, 70)
    }


def budget_compare(a, b, cost="gpu_hours"):
    """Right-continuous last measured performance, no unobserved extrapolation."""
    for data in (a, b):
        if not data or any(
            not math.isfinite(p[cost]) or p[cost] <= 0 or not 0 <= p["success"] <= 1 for p in data
        ):
            raise ValueError("Missing or invalid measured development results")
        if any(y[cost] <= x[cost] for x, y in itertools.pairwise(data)):
            raise ValueError("Non-increasing compute ledger")
    lo, hi = max(a[0][cost], b[0][cost]), min(a[-1][cost], b[-1][cost])

    def measured(data):
        if lo > hi:
            return {"success": None, "mean_auc": None}
        rows = [p for p in data if p[cost] <= hi]
        area = sum(
            (min(hi, y[cost]) - max(lo, x[cost])) * x["success"]
            for x, y in zip(rows, rows[1:] + [{cost: hi}])
            if y[cost] > lo
        )
        return {"success": rows[-1]["success"], "mean_auc": area / (hi - lo) if hi > lo else None}

    x, y = milestones(a, cost), milestones(b, cost)
    return {
        "common_interval": [lo, hi] if hi >= lo else None,
        "baseline": measured(a),
        "candidate": measured(b),
        "targets": {
            t: {"baseline": x[t], "candidate": y[t], "speedup": x[t] / y[t] if x[t] and y[t] else None}
            for t in x
        },
    }


def verified_curve(root, cfg, reference):
    """Only complete, aligned development runs may enter a formal cost comparison."""
    path = root / "status.json"
    if not path.exists() or read(path)["state"] != "completed" or cfg["stage"] != 2:
        raise ValueError("Efficiency comparison requires completed training")
    data = curve(root.name)
    switch = read(root / "switch.json")
    if cfg["variant"].startswith("M6") and not (switch.get("semantic") or {}).get("passed"):
        raise ValueError("Semantic validation gate not passed")
    dev = read(root / "dev.json")
    step = 0
    total = sum(cfg["totals"])
    for p in data:
        step = interval_end(step, cfg["steps_per_epoch"], cfg["schedule"] in ("early", "intent"))
        if (
            p["step"] != step
            or p["stage"] != (1 if step <= switch["step"] else 2)
            or dev.get(p["checkpoint"]) != p["job"]
        ):
            raise ValueError("Development schedule differs from training record")
        job = store.job(p["job"])
        rows = store.episodes(p["job"])
        if (
            job["preset"] != "dev"
            or job["state"] != "completed"
            or not job["auto"]
            or job["checkpoints"] != [p["checkpoint"]]
            or len(rows) != job["total"]
            or not rows
        ):
            raise ValueError("Incomplete development curve")
        scenes = sorted(
            (
                r["suite"],
                r["task"],
                r["trial"],
                r["scene_seed"],
                r["initial_hash"],
                r["instruction"],
                r.get("layout_hash"),
                r.get("observation_hash"),
                r.get("render_size"),
            )
            for r in rows
        )
        if reference is None:
            reference = scenes
        if scenes != reference:
            raise ValueError("Unmatched development scenes")
        score = compare(rows)["models"]["A"]["success"]
        if not math.isclose(p["success"], score, abs_tol=1e-8):
            raise ValueError("Development score differs from recorded outcomes")
    if step != total or not 0 < switch["step"] < total or len(dev) != len(data):
        raise ValueError("Incomplete development curve")
    return data, reference


def efficiency(experiment, baseline, candidate, seeds, schedule=None, feedback_every=None):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose unique training seeds")
    per_seed = {}
    protocol = None
    reference = None
    for seed in seeds:
        values = []
        names = []
        for v, freq in ((baseline, None), (candidate, feedback_every)):
            name = f"{experiment}-{v}-seed{seed}" + suffix(experiment, v, schedule, freq)
            if name in names:
                raise ValueError("Identical runs")
            names.append(name)
            root = RUNS / "experiments" / name
            cfg = read(root / "config.json")
            sig = [
                cfg[k]
                for k in (
                    "manifest",
                    "protocol",
                    "batch",
                    "totals",
                    "gpus",
                    "micro",
                    "zero",
                    "cache",
                    "workers",
                    "schedule",
                    "steps_per_epoch",
                )
            ]
            if (
                cfg["smoke"]
                or cfg["seed"] != seed
                or cfg["variant"] != v
                or (protocol is not None and sig != protocol)
            ):
                raise ValueError("Incompatible efficiency protocols")
            protocol = sig
            data, reference = verified_curve(root, cfg, reference)
            values.append(data)
        by_cost = {p["gpu_hours"]: p for p in values[1]}
        per_seed[seed] = {
            "runs": names,
            "train": budget_compare(*values),
            "with_dev": budget_compare(*values, cost="total_gpu_hours"),
            "candidate_feedback_windows_at_target": {
                t: by_cost[c]["feedback_windows"] if c is not None else None
                for t, c in milestones(values[1]).items()
            },
        }

    def summary(t):
        vals = [r["train"]["targets"][t]["speedup"] for r in per_seed.values()]
        return {
            "matched": sum(v is not None for v in vals),
            "median_speedup": median(vals) if all(vals) else None,
        }

    return {
        "experiment": experiment,
        "metric": "efficiency",
        "per_seed": per_seed,
        "targets": {t: summary(t) for t in ("30", "50", "70")},
    }


def probe_files():
    from nomoswam.config import digest

    root = RUNS / "probes"
    files = {}
    for path in root.rglob("probe.json"):
        rel = path.relative_to(root).as_posix()
        files[digest(rel)[:20]] = path
    return files


def probe_detail(pid):
    path = probe_files()[pid]
    d = read(path)
    d.setdefault("mode", "response")
    d.setdefault("checkpoint", path.relative_to(RUNS / "probes").parts[0])
    d.setdefault("clips", [{"label": k, "file": k + ".mp4", "paired": True} for k in d.get("order", [])])
    for i, clip in enumerate(d["clips"]):
        clip["url"] = f"/api/probes/{pid}/clips/{i}"
    return d


def clip_path(pid, index):
    path = probe_files()[pid]
    clips = probe_detail(pid)["clips"]
    if index < 0 or index >= len(clips):
        raise KeyError("Unknown clip")
    f = (path.parent / clips[index]["file"]).resolve()
    if f.parent != path.parent.resolve() or f.suffix != ".mp4" or not f.is_file():
        raise KeyError("Unknown clip")
    return f


def probe_report():
    from nomoswam.evaluation.metrics import task_rate

    rows = []
    for pid, path in sorted(
        probe_files().items(), key=lambda item: item[1].stat().st_mtime, reverse=True
    ):
        d = read(path)
        item = {
            k: d.get(k)
            for k in (
                "seed",
                "prefix",
                "ranking",
                "near_win",
                "acceptance",
                "direction_win",
                "prompt_win",
                "coverage",
                "diversity",
            )
        }
        item.update(
            id=pid,
            mode=d.get("mode", "response"),
            suite=d["scene"]["suite"],
            task=d["scene"]["task"],
            checkpoint=d.get("checkpoint", path.relative_to(RUNS / "probes").parts[0]),
        )
        rows.append(item)
    stats = {}
    for ckpt in sorted({r["checkpoint"] for r in rows}):
        group = [r for r in rows if r["checkpoint"] == ckpt]
        stats[ckpt] = {
            k: task_rate(group, k)
            for k in (
                "ranking",
                "near_win",
                "acceptance",
                "direction_win",
                "prompt_win",
                "coverage",
                "diversity",
            )
        }
    return {"items": rows, "by_checkpoint": stats}
