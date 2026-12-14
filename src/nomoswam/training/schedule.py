"""One global step index and one set of development windows across stage changes."""

from nomoswam.config import MODEL, TRAIN, read


def interval_end(step, per, early):
    epoch, offset = divmod(step, per)
    parts = 4 if early else 1
    return epoch * per + next(
        (per * i + parts - 1) // parts
        for i in range(1, parts + 1)
        if (per * i + parts - 1) // parts > offset
    )


def offset(run, cfg):
    if cfg["stage"] == 1:
        return 0
    path = run / "switch.json"
    return read(path)["step"] if path.exists() else cfg["totals"][0]


def counts(cfg, step, switch, calibration=0):
    """Example forwards for optimization, independent of microbatching and recomputation."""
    opt = TRAIN["variants"][cfg["variant"]]
    first = min(step, switch)
    second = step - first
    mix = (
        (second + cfg["feedback_every"] - 1) // cfg["feedback_every"]
        if opt["objective"] != "supervised"
        else 0
    )
    b = cfg["batch"]
    supervised = step if opt["bridge"] == "none" else first
    return {
        "windows": step * b,
        "calibration_windows": calibration,
        "feedback_windows": mix * b,
        "action_calls": (step + MODEL["action_steps"] * mix) * b,
        "video_calls": (
            supervised + MODEL["bridge_steps"] * mix + 2 * mix * (opt["objective"] == "double_cfg")
        )
        * b,
        "teacher_calls": (2 * mix + first * (opt["prior"] == "domain")) * b + 2 * calibration,
    }


def suffix(experiment, variant, schedule=None, feedback_every=None):
    default = "early" if experiment.endswith("_100pct") else "legacy"
    freq = 8 if variant.startswith("M6") else 1
    return (f"-{schedule}" if schedule and schedule != default else "") + (
        f"-every{feedback_every}" if feedback_every and feedback_every != freq else ""
    )
