"""Launched with the isolated simulator Python. The inherited pipe is private to the worker."""

import importlib
import os
import random
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import yaml


class Libero:
    def __init__(self, root):
        sys.path.insert(0, str(root))
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv

        self.benchmark = benchmark
        self.factory = OffScreenRenderEnv
        self.root = root / "libero/libero"
        self.env = None
        self.task = None

    def reset(self, c):
        import torch

        if self.task != c["task"]:
            self.close()
            suite = self.benchmark.get_benchmark_dict()[c["suite"]]()
            # LeRobot task_index is in a different order from the simulator.
            (task,) = [
                suite.get_task(i) for i in range(10) if suite.get_task(i).language == c["language"]
            ]
            f = self.root / "bddl_files" / task.problem_folder / task.bddl_file
            self.env = self.factory(bddl_file_name=str(f), camera_heights=256, camera_widths=256)
            self.states = torch.load(
                self.root / "init_files" / task.problem_folder / task.init_states_file,
                map_location="cpu",
                weights_only=False,
            )
            self.instruction = task.language
            self.task = c["task"]
        seed = c["scene_seed"]
        np.random.seed(seed)
        random.seed(seed)
        self.env.seed(seed)
        self.env.reset()
        if c["dev"]:
            # Use independent procedural resets, never an official evaluation state.
            obs = self.env.reset()
        else:
            obs = self.env.set_init_state(self.states[c["trial"]])
        for _ in range(c["settle"]):
            obs, _, _, _ = self.env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        return dict(
            **self.pack(obs),
            scene_state=self.env.get_sim_state(),
            instruction=self.instruction,
            scene_seed=seed,
            limit=c["limit"],
        )

    @staticmethod
    def pack(obs):
        from robosuite.utils.transform_utils import quat2axisangle

        q = obs["robot0_eef_quat"].copy()
        state = np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(q), obs["robot0_gripper_qpos"])
        ).astype("float32")
        images = [
            np.ascontiguousarray(obs[k][::-1, ::-1])
            for k in ("agentview_image", "robot0_eye_in_hand_image")
        ]
        return {"state": state, "images": images}

    def step(self, action):
        obs, _, done, _ = self.env.step(action)
        return dict(**self.pack(obs), success=bool(done), done=bool(done))

    def progress(self, task):
        if task not in ("libero_goal/3", "libero_goal/4"):
            return None
        states = self.env.env.object_states_dict
        target = "plate_1" if task.endswith("/3") else "flat_stove_1_cook_region"
        delta = (
            states["akita_black_bowl_1"].get_geom_state()["pos"] - states[target].get_geom_state()["pos"]
        )
        return -float(np.linalg.norm(delta[:2]))

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class RoboTwin:
    def __init__(self, root):
        os.chdir(root)
        sys.path[:0] = [str(root), str(root / "description/utils")]
        from envs.utils.create_actor import UnStableError
        from generate_episode_instructions import generate_episode_descriptions

        self.unstable = UnStableError
        self.generate = generate_episode_descriptions
        self.env = None

    @staticmethod
    def options(c):
        def load(f):
            return yaml.safe_load(Path(f).read_text())

        args = load(f"task_config/{c['suite']}.yml")
        robots = load("task_config/_embodiment_config.yml")
        robot = robots[args["embodiment"][0]]["file_path"]
        cam = load("task_config/_camera_config.yml")[args["camera"]["head_camera_type"]]
        args.update(
            task_name=c["task"],
            task_config=c["suite"],
            ckpt_setting="nomoswam",
            eval_mode=True,
            eval_video_log=False,
            render_freq=0,
            head_camera_h=cam["h"],
            head_camera_w=cam["w"],
            dual_arm_embodied=True,
            left_robot_file=robot,
            right_robot_file=robot,
            left_embodiment_config=load(robot + "/config.yml"),
            right_embodiment_config=load(robot + "/config.yml"),
        )
        return args

    def feasible_scene(self, env, trial, seed, args):
        """Search the reserved expert seeds once, before any policy has acted."""
        for candidate in range(seed, seed + 100):
            try:
                random.seed(candidate)
                env.setup_demo(now_ep_num=trial, seed=candidate, is_test=True, **args)
                try:
                    result = env.play_once()
                except AssertionError as exc:
                    # RoboTwin's choose_grasp_pose returns (None, None) when
                    # none of this object's contacts admits a grasp.
                    if str(exc) != "target_pose cannot be None for move action.":
                        raise
                    print(f"Expert rejected seed {candidate}: {exc}", flush=True)
                    continue
                if env.plan_success and env.check_success():
                    return candidate, result
            except self.unstable:
                continue
            finally:
                env.close_env()
        raise RuntimeError("No expert-feasible RoboTwin seed in reserved interval")

    def reset(self, c):
        self.close()
        task = c["task"]
        cls = getattr(importlib.import_module(f"envs.{task}"), task)
        env = cls()
        self.env = env
        args = self.options(c)
        seed = c["scene_seed"]
        instruction = c.get("fixed_prompt")
        # Search once per paired rollout. The other arm reuses the accepted seed and literal prompt.
        if not instruction:
            seed, result = self.feasible_scene(env, c["trial"], seed, args)
            random.seed(seed)
            np.random.seed(seed)
            descriptions = self.generate(task, [result["info"]], 100)
            instruction = str(np.random.choice(descriptions[0][c["instruction"]]))
        random.seed(seed)
        env.setup_demo(now_ep_num=c["trial"], seed=seed, is_test=True, **args)
        env.set_instruction(instruction=instruction)
        poses = [np.r_[a.get_pose().p, a.get_pose().q] for a in env.scene.get_all_actors()]
        return dict(
            **self.pack(),
            scene_state=np.asarray(poses).ravel(),
            instruction=instruction,
            scene_seed=seed,
            limit=env.step_lim,
        )

    def pack(self):
        obs = self.env.get_obs()
        return {
            "state": np.asarray(obs["joint_action"]["vector"], dtype=np.float32),
            "images": [
                obs["observation"][k]["rgb"] for k in ("head_camera", "left_camera", "right_camera")
            ],
        }

    def step(self, action):
        self.env.take_action(np.asarray(action), action_type="qpos")
        success = bool(self.env.eval_success)
        return dict(
            **self.pack(), success=success, done=success or self.env.take_action_cnt >= self.env.step_lim
        )

    def progress(self, task):
        if task not in ("place_a2b_left", "place_a2b_right"):
            return None
        delta = self.env.object.get_pose().p - self.env.target_object.get_pose().p
        delta[0] -= -0.13 if task.endswith("left") else 0.13
        return -float(np.linalg.norm(delta[:2]))

    def close(self):
        if self.env is not None:
            self.env.close_env(clear_cache=True)
            self.env = None


def main():
    channel = Connection(int(sys.argv[1]))
    sim = None
    try:
        sim = (Libero if sys.argv[2] == "libero" else RoboTwin)(Path(sys.argv[3]))
        while True:
            op, data = channel.recv()
            if op == "stop":
                break
            if op not in ("reset", "step", "progress"):
                raise ValueError(op)
            value = getattr(sim, op)(data)
            channel.send({"progress": value} if op == "progress" else value)
    except EOFError:
        pass
    except Exception:  # noqa: BLE001 - forward all simulator failures over the private pipe
        channel.send({"error": traceback.format_exc()})
    finally:
        if sim is not None:
            sim.close()
        channel.close()


if __name__ == "__main__":
    main()
