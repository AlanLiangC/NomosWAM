"""Exercise the same process boundary and action API as a real evaluation."""

import argparse
from contextlib import closing

import numpy as np

from nomoswam.config import BENCH, EVAL
from nomoswam.data.manifest import tasks
from nomoswam.evaluation.client import Simulator, scene


def check(bench, all_tasks, suites):
    with closing(Simulator(bench, suites)) as sim:
        for suite in suites or BENCH[bench]["suites"]:
            assert suite in BENCH[bench]["suites"]
            ids = [t for t in tasks(bench) if bench == "robotwin" or t.startswith(suite + "/")]
            for task in ids if all_tasks else ids[:1]:
                c = scene(
                    {"benchmark": bench, "seed": 42, "preset": "custom", "instruction": "unseen"},
                    suite,
                    task,
                    0,
                )
                obs = sim.request("reset", c)
                print(
                    task,
                    suite,
                    obs["instruction"],
                    obs["state"],
                    [i.shape for i in obs["images"]],
                    flush=True,
                )
                if bench == "libero":
                    config = EVAL[bench]
                    if obs["render_size"] != config["render_size"]:
                        raise ValueError("Unexpected camera size")
                    actions = [[0.0] * 6 + [-1.0]] * config["replan"]
                    reference = []
                    for action in actions:
                        result = sim.request("step", action)
                        reference.append(result["state"])
                        if result["done"]:
                            break
                else:
                    actions = np.tile(obs["state"], (20, 1))
                    actions[:, [0, 7]] += np.linspace(0.0, 0.04, 20)[:, None]
                    reference = []
                    for action in actions:
                        result = sim.request("step", action)
                        reference.append(result["state"])
                        if result["done"]:
                            break
                assert np.isfinite(result["state"]).all()
                rep = sim.request(
                    "reset", {**c, "scene_seed": obs["scene_seed"], "fixed_prompt": obs["instruction"]}
                )
                np.testing.assert_allclose(obs["scene_state"], rep["scene_state"], atol=1e-5)
                np.testing.assert_allclose(obs["state"], rep["state"], atol=1e-5)
                if bench == "libero":
                    for key in ("layout_hash", "observation_hash"):
                        if obs[key] != rep[key]:
                            raise ValueError(f"Reset drift in {task} {key}")
                    fast = sim.request(
                        "advance", {"actions": actions, "stride": config["full_video_stride"]}
                    )
                    np.testing.assert_array_equal(fast["states"], reference)
                    np.testing.assert_array_equal(fast["images"], result["images"])
                else:
                    fast = sim.request("advance", {"actions": actions, "stride": 10})
                    np.testing.assert_allclose(fast["states"], reference, atol=1e-5)
                    assert len(fast["frames"]) == (len(reference) + 9) // 10
                    print("qpos control parity", task, suite, fast["executed"], flush=True)
                assert fast["success"] == result["success"] and fast["executed"] == len(reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=BENCH)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--suite", action="append")
    args = parser.parse_args()
    check(args.benchmark, args.all, args.suite)
