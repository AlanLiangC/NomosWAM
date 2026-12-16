"""Post-hoc outcome audit for a completed LIBERO job, in the isolated lib311 simulator."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(LIBERO_CONFIG_PATH=str(ROOT / ".runtime/libero_config"), MUJOCO_GL="egl")
targets = ["plate_1", "flat_stove_1_cook_region", "wooden_cabinet_1_top_side"]


class BowlProbe:
    bowl = "akita_black_bowl_1"

    def __init__(self, env):
        self.start = float(env.object_states_dict[self.bowl].get_geom_state()["pos"][2])
        self.peak = self.start
        self.hits = set()

    def satisfied(self, env):
        return [i + 3 for i, t in enumerate(targets) if env._eval_predicate(["on", self.bowl, t])]

    def update(self, env):
        self.peak = max(self.peak, float(env.object_states_dict[self.bowl].get_geom_state()["pos"][2]))
        self.hits.update(self.satisfied(env))

    def result(self, env, states, actions):
        return {
            "peak_lift": self.peak - self.start,
            "touched": sorted(self.hits),
            "final": self.satisfied(env),
        }


def replay(rows, probe=None, rendered=False):
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    suite = benchmark.get_benchmark_dict()[rows[0]["suite"]]()
    task = next(t for t in map(suite.get_task, range(10)) if t.language == rows[0]["instruction"])
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    initial = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    states = torch.load(initial, map_location="cpu", weights_only=False)
    if rendered:
        (size,) = {r.get("render_size", 256) for r in rows}
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
    else:
        env = ControlEnv(
            bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False, hard_reset=True
        )

    def q(obs):
        return np.r_[
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"].copy()),
            obs["robot0_gripper_qpos"],
        ].astype(np.float32)

    initial_samplers = tuple(env.env.object_property_initializers)
    output = []
    if probe is None:
        probe = BowlProbe
    try:
        for row in rows:
            if "layout_hash" in row:
                env.env.object_property_initializers[:] = initial_samplers
            seed = row["scene_seed"]
            np.random.seed(seed)
            random.seed(seed)
            env.seed(seed)
            env.reset()
            env.set_init_state(states[row["trial"]])
            for _ in range(30):
                obs = env.step([0.0] * 6 + [-1.0])[0]
            digest = hashlib.sha256(
                np.rint(np.r_[q(obs), env.get_sim_state()] * 1e4).astype("<i8").tobytes()
            ).hexdigest()
            trace = json.loads(
                (ROOT / "runs/evaluations" / row["job"] / row["id"] / "trace.json").read_text()
            )
            metric = probe(env.env)
            measured = [q(obs)]
            for a in trace["actions"]:
                obs, _, done, _ = env.step(np.array(a, dtype=np.float32))
                measured.append(q(obs))
                metric.update(env.env)
                if done:
                    break
            errors = np.abs(np.stack(measured) - np.asarray(trace["states"][: len(measured)])).max(1)
            d = errors.max()
            layout = hashlib.sha256(
                env.sim.model.body_pos.tobytes() + env.sim.model.body_quat.tobytes()
            ).hexdigest()
            ok = (
                row.get("layout_hash", layout) == layout
                and digest == row["initial_hash"]
                and d < 1.0e-4
                and bool(done) == row["success"]
                and len(measured) == row["steps"] + 1
            )
            output.append(
                {
                    "id": row["id"],
                    "task": row["task"],
                    "verified": bool(ok),
                    "job": row["job"],
                    "trial": row["trial"],
                    "rendered": rendered,
                    "initial_matches": digest == row["initial_hash"],
                    "first_drift": int(np.argmax(errors >= 1e-4)) if d >= 1e-4 else None,
                    **metric.result(env.env, np.asarray(measured), np.array(trace["actions"])),
                    "success": row["success"],
                    "max_state_error": float(d),
                }
            )
    finally:
        env.close()
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with sqlite3.connect(f"file:{ROOT}/runs/queue.db?mode=ro", uri=True) as db:
        cases = [
            json.loads(x[0])
            for x in db.execute("SELECT payload FROM episodes WHERE job=? ORDER BY idx", (args.job,))
        ]
    groups = []
    for i in (3, 4, 5):
        rows = [x for x in cases if x["task"] == f"libero_goal/{i}" and x["arm"] == "A"]
        if len(rows) != 50 or any(r["success"] is None for r in rows):
            raise ValueError("Expected a completed official set of 50 rollouts per bowl command")
        groups.extend([rows[j::10] for j in range(10) if rows[j::10]])
    with get_context("fork").Pool(min(30, len(groups))) as pool:
        items = [r for group in pool.map(replay, groups) for r in group]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(items))
    print(len(items), Counter((r["task"], r["verified"], r["success"]) for r in items))
    if not all(r["verified"] for r in items):
        raise RuntimeError("Replay diverged from recorded states, outcomes, lengths or initial hashes")
    for i in (3, 4, 5):
        failed = [r for r in items if r["task"] == f"libero_goal/{i}" and not r["success"]]
        print(
            i,
            "failed",
            len(failed),
            "lift > 5 cm",
            sum(r["peak_lift"] > 0.05 for r in failed),
            "any time",
            Counter(tuple(r["touched"]) for r in failed),
            "final",
            Counter(tuple(r["final"]) for r in failed),
        )
