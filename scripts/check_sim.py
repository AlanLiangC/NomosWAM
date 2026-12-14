"""Exercise the same process boundary and action API as a real evaluation."""

import argparse
from contextlib import closing

import numpy as np

from nomoswam.config import BENCH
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
                result = sim.request("step", [0.0] * 6 + [-1.0] if bench == "libero" else obs["state"])
                assert np.isfinite(result["state"]).all()
                rep = sim.request(
                    "reset", {**c, "scene_seed": obs["scene_seed"], "fixed_prompt": obs["instruction"]}
                )
                np.testing.assert_allclose(obs["scene_state"], rep["scene_state"], atol=1e-5)
                np.testing.assert_allclose(obs["state"], rep["state"], atol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=BENCH)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--suite", action="append")
    args = parser.parse_args()
    check(args.benchmark, args.all, args.suite)
