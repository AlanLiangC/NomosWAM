"""Launched with the isolated simulator Python. The inherited pipe is private to the worker."""

import hashlib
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
        self.render_size = None
        self.goal_specs = {}
        self.checks = {}

    def training_checks(self, c):
        """Reuse native predicates only within the shared LIBERO-Goal scene."""
        if not c.get("outcome_checks"):
            return {}
        if not c["dev"] or c["suite"] != "libero_goal":
            raise ValueError("Extra goal predicates are restricted to training resets in LIBERO-Goal")
        if not self.goal_specs:
            from libero.libero.envs.bddl_utils import robosuite_parse_problem

            suite = self.benchmark.get_benchmark_dict()["libero_goal"]()
            for i in range(10):
                task = suite.get_task(i)
                path = self.root / "bddl_files" / task.problem_folder / task.bddl_file
                self.goal_specs[task.language] = robosuite_parse_problem(str(path))["goal_state"]
        objects = self.env.env.object_states_dict
        return {
            label: goal
            for label, goal in self.goal_specs.items()
            if goal and all(arg in objects for state in goal for arg in state[1:])
        }

    def outcomes(self):
        if not self.checks:
            return {}
        evaluate = self.env.env._eval_predicate
        return {"outcomes": {k: all(evaluate(s) for s in goal) for k, goal in self.checks.items()}}

    def reset(self, c):
        import torch

        size = c["render_size"]
        if size not in (256, 512):
            raise ValueError(f"Unsupported LIBERO camera resolution {size}")
        seed = c["scene_seed"]
        np.random.seed(seed)
        random.seed(seed)
        if self.env is None or c.get("rebuild") or self.task != c["task"] or self.render_size != size:
            self.close()
            suite = self.benchmark.get_benchmark_dict()[c["suite"]]()
            # LeRobot task_index is in a different order from the simulator.
            (task,) = [
                suite.get_task(i) for i in range(10) if suite.get_task(i).language == c["language"]
            ]
            f = self.root / "bddl_files" / task.problem_folder / task.bddl_file
            self.env = self.factory(bddl_file_name=str(f), camera_heights=size, camera_widths=size)
            # LIBERO appends samplers on every hard reset. Restore the list present on
            # first construction or fixed fixtures drift even with identical qpos and seeds.
            self.initial_samplers = tuple(self.env.env.object_property_initializers)
            self.states = torch.load(
                self.root / "init_files" / task.problem_folder / task.init_states_file,
                map_location="cpu",
                weights_only=False,
            )
            self.instruction = task.language
            self.task = c["task"]
            self.render_size = size
        if self.instruction != c["language"]:
            raise ValueError("Task and language mismatch")
        self.env.env.object_property_initializers[:] = self.initial_samplers
        np.random.seed(seed)
        random.seed(seed)
        self.env.seed(seed)
        self.env.reset()
        if c["dev"]:
            # Use independent procedural resets, never an official evaluation state.
            obs = self.env.reset()
        else:
            obs = self.env.set_init_state(self.states[c["trial"]])
        if c["settle"]:
            for obs, _, _ in self._steps([[0.0] * 6 + [-1.0]] * c["settle"], c["settle"], False):
                pass
        self.checks = self.training_checks(c)
        frame = self.pack(obs)
        if any(v.shape != (size, size, 3) or v.dtype != np.uint8 for v in frame["images"]):
            raise ValueError("Unexpected LIBERO camera shape or dtype")
        return dict(
            **frame,
            render_size=size,
            **self.outcomes(),
            scene_state=self.env.get_sim_state(),
            observation_hash=hashlib.sha256(
                frame["state"].tobytes() + b"".join(v.tobytes() for v in frame["images"])
            ).hexdigest(),
            layout_hash=hashlib.sha256(
                self.env.sim.model.body_pos.tobytes() + self.env.sim.model.body_quat.tobytes()
            ).hexdigest(),
            instruction=self.instruction,
            scene_seed=seed,
            limit=c["limit"],
        )

    @staticmethod
    def proprio(obs):
        from robosuite.utils.transform_utils import quat2axisangle

        q = obs["robot0_eef_quat"].copy()
        return np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(q), obs["robot0_gripper_qpos"])
        ).astype("float32")

    @staticmethod
    def images(obs):
        return [
            np.ascontiguousarray(obs[k][::-1, ::-1])
            for k in ("agentview_image", "robot0_eye_in_hand_image")
        ]

    def pack(self, obs):
        return {"state": self.proprio(obs), "images": self.images(obs)}

    def step(self, action):
        obs, _, done, _ = self.env.step(action)
        return dict(**self.pack(obs), success=bool(done), done=bool(done))

    def _steps(self, actions, stride, stop_on_success=True):
        """Skip unused pixels only. Never reset or force-advance the sensor clocks."""
        env = self.env.env
        cameras = [env._observables[k] for k in ("agentview_image", "robot0_eye_in_hand_image")]
        sensors = [camera._sensor for camera in cameras]

        def unused(_cache):
            return np.zeros((2, 2, 3), np.uint8)

        unused.__modality__ = sensors[0].__modality__

        try:
            for count, a in enumerate(actions, 1):
                capture = count % stride == 0 or count == len(actions)
                for cam, sensor in zip(cameras, sensors):
                    cam._sensor = sensor if capture else unused
                obs, _, done, _ = self.env.step(a)
                terminal = stop_on_success and bool(done)
                if terminal and not capture:
                    # Capture an early termination without resampling robot sensors.
                    for cam, sensor in zip(cameras, sensors):
                        obs[cam.name] = sensor(env._obs_cache)
                yield obs, terminal, capture or terminal
                if terminal:
                    break
        finally:
            for cam, sensor in zip(cameras, sensors):
                cam._sensor = sensor

    def advance(self, data):
        actions, stride = data["actions"], data["stride"]
        if not len(actions) or stride < 1:
            raise ValueError("Empty action sequence or invalid video stride")
        states, frames = [], []
        for obs, done, capture in self._steps(actions, stride):
            states.append(self.proprio(obs))
            if capture:
                frames.append(self.images(obs))
        if any(v.shape != (self.render_size, self.render_size, 3) for pair in frames for v in pair):
            raise RuntimeError("A required LIBERO camera observation was skipped")
        return dict(
            images=frames[-1],
            frames=frames,
            state=states[-1],
            states=np.stack(states),
            success=done,
            done=done,
            executed=len(states),
            **self.outcomes(),
        )

    def chunk(self, actions):
        data = self.advance({"actions": actions, "stride": len(actions)})
        data.pop("frames")
        data.pop("states")
        return data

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
            if op not in ("reset", "step", "progress", "chunk", "advance"):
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
