import os
import subprocess
import threading
from multiprocessing import Pipe
from pathlib import Path

import yaml

from nomoswam.config import EVAL, RUNTIME
from nomoswam.data.manifest import task_labels


def paths(bench):
    prefix = bench.upper()
    default = "lib311" if bench == "libero" else "rt311"
    exe = Path(os.getenv(prefix + "_PYTHON", RUNTIME / f"envs/{default}/bin/python"))
    root = Path(
        os.getenv(prefix + "_ROOT", RUNTIME / "sim" / ("LIBERO" if bench == "libero" else "RoboTwin"))
    )
    return exe, root.resolve()


def missing(bench, suites=None):
    exe, root = paths(bench)
    files = (
        ["libero/libero/" + f for f in ("init_files", "assets", "bddl_files")]
        if bench == "libero"
        else [
            "task_config/_eval_step_limit.yml",
            "assets/embodiments/aloha-agilex/curobo_left.yml",
            "assets/objects/objaverse/list.json",
            "envs/adjust_bottle.py",
        ]
    )
    if bench == "robotwin" and (not suites or "demo_randomized" in suites):
        files.append("assets/background_texture/unseen")
    return [str(x) for x in [exe, *[root / f for f in files]] if not x.exists()]


class Simulator:
    def __init__(self, bench, suites=None, *, gpu=None):
        self.benchmark = bench
        self.suites = suites
        self.gpu = gpu
        self._start()

    def _start(self):
        bench, suites, gpu = self.benchmark, self.suites, self.gpu
        exe, root = paths(bench)
        problems = missing(bench, suites)
        if problems:
            raise FileNotFoundError(f"{bench} needs scripts/setup_sim.sh: {problems}")
        env = {**os.environ, "PYTHONPATH": "", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}
        if gpu is not None:
            env.update(MUJOCO_EGL_DEVICE_ID=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu))
        if bench == "libero":
            config = RUNTIME / "libero_config"
            config.mkdir(exist_ok=True, parents=True)
            env["LIBERO_CONFIG_PATH"] = str(config)
            path = root / "libero/libero"
            cfg = {
                k: str(path / v)
                for k, v in {
                    "benchmark_root": ".",
                    "bddl_files": "bddl_files",
                    "assets": "assets",
                    "init_states": "init_files",
                    "datasets": ".",
                }.items()
            }
            tmp = config / f"config-{os.getpid()}-{threading.get_ident()}.yaml"
            tmp.write_text(yaml.safe_dump(cfg))
            tmp.replace(config / "config.yaml")
        self.channel, child = Pipe()
        self.proc = subprocess.Popen(
            [
                str(exe),
                str(Path(__file__).with_name("simulator.py")),
                str(child.fileno()),
                bench,
                str(root),
            ],
            pass_fds=(child.fileno(),),
            env=env,
        )
        child.close()

    def request(self, op, value):
        result = self._request(op, value)
        # The RoboTwin expert occasionally produces a degenerate orientation
        # during seed selection. Retry exactly the same reservation in a fresh
        # process, once. Never retry policy actions or change the episode seed.
        err = result.get("error", "")
        if (
            op == "reset"
            and self.benchmark == "robotwin"
            and "in feasible_scene" in err
            and "mat2quat" in err
            and "LinAlgError: Eigenvalues did not converge" in err
        ):
            print("Restarting expert reset", value["task"], value["scene_seed"], flush=True)
            self.close()
            self._start()
            result = self._request(op, value)
            result["expert_restarts"] = 1
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def _request(self, op, value):
        self.channel.send((op, value))
        if not self.channel.poll(600 if op == "reset" else 120):
            raise TimeoutError(f"Simulator {op} timed out")
        return self.channel.recv()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.channel.send(("stop", None))
                self.proc.wait(timeout=12)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.channel.close()


def scene(config, suite, task, trial):
    bench = config["benchmark"]
    p = EVAL[bench]
    dev = config["preset"] == "dev"
    # Non-overlapping intervals reserve 100 candidate seeds per RoboTwin scene.
    seed = config["seed"] + (10000 if dev else 0)
    return {
        **({"render_size": config.get("render_size", p["render_size"])} if bench == "libero" else {}),
        "language": task_labels(bench).get(task),
        "suite": suite,
        "task": task,
        "trial": trial,
        "dev": dev,
        "instruction": config["instruction"],
        "scene_seed": seed if bench == "libero" and not dev else (seed + 1) * 100000 + trial * 100,
        "settle": p.get("settle"),
        "limit": p.get("max_steps", {}).get(suite),
    }
