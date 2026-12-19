"""Single-source changes to the registered LIBERO recipe for trainer and launcher."""

from nomoswam.config import config


def recipe(arm, seed):
    cfg = config("experiment/effect")
    plan = config("experiment/libero_ablation")
    changes = {"full": {}, "no_align": {"semantic": 0.0}, "zero_margin": {"tolerance": 0.0}}
    if arm not in changes or seed not in plan["seeds"] or changes != plan["arms"]:
        raise ValueError("Unregistered LIBERO contrast")
    if arm == "full" and seed == cfg["seed"]:
        return cfg
    return {
        **cfg,
        **changes[arm],
        "name": f"libero-effect-{arm.replace('_', '-')}-seed{seed}",
        "seed": seed,
        "ablation": arm,
        "eval_seed": plan["eval_seed"],
        "reference": plan["reference"],
    }


IDENTITY = (
    "scene_seed",
    "instruction",
    "initial_hash",
    "layout_hash",
    "observation_hash",
    "render_size",
    "limit",
    "fps",
)


def index_episodes(rows):
    result = {}
    for row in rows:
        key = row["suite"], row["task"], row["trial"]
        if (
            row["arm"] != "A"
            or type(row["success"]) is not bool
            or key in result
            or any(row.get(field) in (None, "") for field in IDENTITY)
        ):
            raise ValueError(f"Invalid or duplicate LIBERO row {key}")
        result[key] = row
    return result


def paired_outcomes(reference, current, cases, trials):
    """Retain every fixed trial and reject any mismatched start before comparing runs."""
    import numpy as np

    expected = {(s, t, i) for s, t in cases for i in range(trials)}
    if not expected or current.keys() != expected or reference.keys() != expected:
        raise ValueError("Missing or unexpected LIBERO episodes")
    outcomes = []
    for suite, task in cases:
        values = []
        for trial in range(trials):
            key = suite, task, trial
            row = current[key]
            if any(row[k] != reference[key][k] for k in IDENTITY):
                raise ValueError(f"Initial conditions differ at {key}")
            values.append(row["success"])
        outcomes.append(values)
    return np.array(outcomes, dtype=bool)


def counts(full, other):
    import numpy as np

    if full.shape != other.shape or full.dtype != bool or other.dtype != bool or not full.size:
        raise ValueError("Expected paired boolean outcomes")
    return {
        "n": full.size,
        "both_succeed": int((full & other).sum()),
        "full_only": int((full & ~other).sum()),
        "control_only": int((~full & other).sum()),
        "both_fail": int((~full & ~other).sum()),
        "gain_pp": round(float(100 * (np.mean(full) - np.mean(other))), 6),
    }


def contrast(full, other, plan, suites):
    """Paired arrays are [training seed, suite, task, trial], never independent episodes."""
    import numpy as np

    result = counts(full, other)
    seeds = plan["seeds"]
    if full.ndim != 4 or full.shape[:2] != (len(seeds), len(suites)):
        raise ValueError("Unexpected seed or suite axis")
    delta = (full.mean(-1) - other.mean(-1)) * 100
    n_seed, n_suite, n_task = delta.shape
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = plan["resamples"]
    ix = rng.integers(n_task, size=(draws, n_suite, n_task))
    # The same task indices are used for every seed and both policies.
    boot = delta[:, np.arange(n_suite)[None, :, None], ix].mean((2, 3))
    seed_ix = rng.integers(n_seed, size=(n_seed, draws))
    crossed = np.take_along_axis(boot, seed_ix, axis=0)
    for label, values in (("task_ci_pp", boot), ("crossed_ci_pp", crossed)):
        result[label] = np.quantile(values.mean(0), [0.025, 0.975]).round(6).tolist()
    result["seeds"] = {s: counts(full[i], other[i]) for i, s in enumerate(seeds)}
    result["suites"] = {s: counts(full[:, i], other[:, i]) for i, s in enumerate(suites)}
    return result
