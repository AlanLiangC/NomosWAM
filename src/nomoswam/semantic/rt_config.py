"""Bind full training to the paired pilot, never to a final test score."""

from nomoswam.config import BENCH, EVAL, RUNS, config, read


def plan():
    cfg = config("experiment/robotwin_effect")
    screen = cfg.pop("screen")
    if screen["trials"] != 1:
        raise ValueError("The pilot pairs one accepted scene per task and suite")
    return [
        {
            **cfg,
            **screen,
            "seed": seed,
            "action_mode": mode,
            "spacing": spacing,
            "arm": f"{mode}-{spacing}-{seed}",
        }
        for seed in screen["seeds"]
        for mode in ("absolute", "relative")
        for spacing in (1, 2)
    ]


def selected_config(doc):
    base = RUNS / "reports" / "robotwin-effect-screen"
    jobs = plan()
    if read(base / "plan.json") != jobs:
        raise ValueError("Pilot configuration differs from the current plan")
    for job in jobs:
        meta = read(base / job["arm"] / "train.json")
        if meta["manifest"] != doc["hash"] or meta["cfg"] != job:
            raise ValueError("Pilot training provenance mismatch")
    selected = read(base / "selection.json")
    cfg = config("experiment/robotwin_effect")
    screen = cfg.pop("screen")
    n = len(screen["tasks"]) * len(BENCH["robotwin"]["suites"]) * len(screen["seeds"])
    groups = selected["groups"]
    if set(groups) != {job["arm"].rsplit("-", 1)[0] for job in jobs} or any(
        x["total"] != n or not 0 <= x["success"] <= n or sum(x["seeds"].values()) != x["success"]
        for x in groups.values()
    ):
        raise ValueError("Incomplete pilot results")
    best = min(groups, key=lambda k: (-groups[k]["success"], groups[k]["joint_mae"]))
    if best != selected["selected"] or best != f"{selected['action_mode']}-{selected['spacing']}":
        raise ValueError("Not the pre-specified pilot winner")
    return dict(cfg, action_mode=selected["action_mode"], spacing=selected["spacing"])


def prepare(doc, cfg):
    from nomoswam.config import atomic
    from nomoswam.data.manifest import tasks

    from . import rt_frames, rt_text

    folder = rt_frames.root(doc)
    if not (folder / "full.json").exists():
        rt_frames.prepare(56)
    info = read(folder / "full.json")
    if info != {
        "manifest": doc["hash"],
        "episodes": len(doc["train"]) + len(doc["validation"]),
        "stride": rt_frames.STRIDE,
        "size": rt_frames.SIZE,
    }:
        raise ValueError("RoboTwin RGB or split metadata mismatch")
    if not (folder / "language.pt").exists():
        rt_text.prepare()
    suites = BENCH["robotwin"]["suites"]
    names = tasks("robotwin")
    trials = EVAL["robotwin"]["full_trials"]
    atomic(
        RUNS / "experiments" / cfg["name"] / "evaluation_plan.json",
        {
            "checkpoint": "final_ema",
            "benchmark": "robotwin",
            "preset": "full",
            "suites": suites,
            "tasks": names,
            "trials": trials,
            "seed": cfg["seed"],
            "instruction": EVAL["robotwin"]["instruction"],
            "total": len(suites) * len(names) * trials * (2 if "init_from" in cfg else 1),
            **({"baseline": cfg["init_from"]} if "init_from" in cfg else {}),
        },
    )


def recovery_config(doc, pilot):
    """The short run and the full continuation always start from the original EMA."""
    from .rt_pairs import BASE

    cfg = selected_config(doc)
    overrides = config("experiment/robotwin_recovery")
    screen = overrides.pop("pilot")
    execution = overrides.pop("execution")
    if execution != "overlap":
        raise ValueError("Expected the validated 10-tick overlapping controller")
    cfg.update(overrides)
    if cfg["init_from"] != BASE or cfg["action_mode"] != "absolute" or cfg["spacing"] != 2:
        raise ValueError("Unexpected recovery source or control interface")
    if pilot:
        cfg.update(
            name=cfg["name"] + "-pilot",
            epochs=screen["epochs"],
            episodes_per_task=screen["episodes_per_task"],
        )
    else:
        from .rt_pairs import gate

        gate(recovery_config(doc, True), doc["hash"], screen, execution)
        cfg.update(execution=execution)
    return cfg


def training_episodes(doc, cfg):
    from collections import defaultdict

    if "episodes_per_task" not in cfg:
        return doc["train"]
    groups = defaultdict(list)
    for ep in doc["train"]:
        groups[ep["task"]].append(ep)
    n = cfg["episodes_per_task"]
    if n <= 0 or any(len(v) < n for v in groups.values()):
        raise ValueError("Insufficient training trajectories per task")
    # The manifest already randomizes the order within each task.
    return [ep for task in sorted(groups) for ep in groups[task][:n]]


def initialize(net, cfg, doc):
    import torch

    from nomoswam.orchestration import store

    meta, folder = store.models()[cfg["init_from"]]
    state = torch.load(folder.parents[1] / "resume.pt", map_location="cpu", weights_only=True)
    if (
        meta["manifest"] != doc["hash"]
        or state["manifest"] != doc["hash"]
        or state["config"] != selected_config(doc)
        or meta["step"] != meta["total"]
        or state["step"] != meta["step"]
    ):
        raise ValueError("Expected the final source EMA on the identical split")
    if cfg.get("motion"):
        # Preserve the entire original model and initialize only new parameters.
        extra = {"policy.motion." + k: v for k, v in net.policy.motion.state_dict().items()}
        if extra.keys() & state["ema"].keys():
            raise ValueError("Expected a memoryless source")
        state["ema"].update(extra)
    net.load_state_dict(state["ema"])
    policy = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    current = {k: v for k, v in net.policy.state_dict().items() if not k.startswith("motion.")}
    if current.keys() != policy.keys() or any(not torch.equal(current[k], v) for k, v in policy.items()):
        raise ValueError("Source EMA differs from reference policy")
