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


class UnreachableContact(Exception):
    """The expert found no feasible pose before policy evaluation."""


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
        if c.get("fast_eval"):
            # Skip unused depth/pointcloud/segmentation readbacks; RGB + qpos are all policy uses.
            args["data_type"] = {
                "rgb": True,
                "qpos": True,
                "endpose": False,
                "depth": False,
                "pointcloud": False,
                "mesh_segmentation": False,
                "actor_segmentation": False,
                "third_view": False,
            }
        return args

    @staticmethod
    def play_expert(env, task):
        if task not in ("click_alarmclock", "put_bottles_dustbin"):
            return env.play_once()
        from unittest.mock import patch

        if task == "put_bottles_dustbin":
            # This expert indexes the next grasp even after a failed handoff.
            # The native grasp_actor returns (None, []) when plan_success is false.
            original = env.grasp_actor

            def require_plan(*args, **kwargs):
                if not env.plan_success:
                    raise UnreachableContact("failed expert plan before bottle grasp")
                return original(*args, **kwargs)

            with patch.object(env, "grasp_actor", require_plan):
                return env.play_once()

        # The alarm clock expert slices the pose immediately. Other tasks
        # handle an infeasible contact inside choose_grasp_pose.
        grasp = env.get_grasp_pose

        def require_pose(*args, **kwargs):
            pose = grasp(*args, **kwargs)
            if pose is None:
                raise UnreachableContact("no feasible alarm clock contact")
            return pose

        with patch.object(env, "get_grasp_pose", require_pose):
            return env.play_once()

    @staticmethod
    def setup_scene(env, trial, seed, args):
        random.seed(seed)
        if not args.get("domain_randomization", {}).get("cluttered_table"):
            env.setup_demo(now_ep_num=trial, seed=seed, is_test=True, **args)
            return

        # RoboTwin offsets get_cluttered_table's mutable default lists in
        # place. A bin task can otherwise shift all later tables on this lane.
        from functools import partial
        from unittest.mock import patch

        fresh = partial(env.get_cluttered_table, xlim=[-0.59, 0.59], ylim=[-0.34, 0.34], zlim=[0.741])
        with patch.object(env, "get_cluttered_table", fresh):
            env.setup_demo(now_ep_num=trial, seed=seed, is_test=True, **args)

    def feasible_scene(self, env, trial, seed, args):
        """Search the reserved expert seeds once, before any policy has acted."""
        for candidate in range(seed, seed + 100):
            try:
                self.setup_scene(env, trial, candidate, args)
                try:
                    result = self.play_expert(env, args.get("task_name"))
                except UnreachableContact as exc:
                    print(f"Expert rejected seed {candidate}: {exc}", flush=True)
                    continue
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

    @staticmethod
    def init_success_state(env, task, module):
        """Rebuild the native check_success inputs on every reset, including fixed replays."""
        # The three vendor tasks only initialize these fields at the start of
        # play_once. A paired policy may run in a fresh process without an expert.
        if task == "open_laptop":
            face = module.get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
            env.arm_tag = module.ArmTag("left" if face > 0 else "right")
        elif task in ("place_object_scale", "put_object_cabinet"):
            pos = env.object.get_pose().p
            env.arm_tag = module.ArmTag("right" if pos[0] > 0 else "left")
            if task == "put_object_cabinet":
                env.origin_z = pos[2]

    @staticmethod
    def _patch_fast_robot_planner():
        """In fast_eval qpos mode (no play_once), skip unused 5.5GB CuRobo GPU planner and only init CPU mplib TOPP."""
        from envs.robot.robot import Robot
        from envs.robot.planner import MplibPlanner

        if getattr(Robot, "_nomos_fast_patched", False):
            return

        class _GripperOnlyPlanner:
            @staticmethod
            def plan_grippers(now_val, target_val):
                num_step = 200
                vals = np.linspace(now_val, target_val, num_step)
                return {
                    "num_step": num_step,
                    "per_step": (target_val - now_val) / num_step,
                    "result": vals,
                }

        def _fast_set_planner(self, scene=None):
            self.communication_flag = False
            self.left_planner = _GripperOnlyPlanner()
            self.right_planner = _GripperOnlyPlanner()
            if self.need_topp:
                self.left_mplib_planner = MplibPlanner(
                    self.left_urdf_path,
                    self.left_srdf_path,
                    self.left_move_group,
                    self.left_entity_origion_pose,
                    self.left_entity,
                    self.left_planner_type,
                    scene,
                )
                self.right_mplib_planner = MplibPlanner(
                    self.right_urdf_path,
                    self.right_srdf_path,
                    self.right_move_group,
                    self.right_entity_origion_pose,
                    self.right_entity,
                    self.right_planner_type,
                    scene,
                )

        Robot.set_planner = _fast_set_planner
        Robot._nomos_fast_patched = True

    def reset(self, c):
        # All benchmark scenes have the same ALOHA embodiment. Keep the vendor
        # planner alive like repeated setup_demo calls in the official evaluator.
        fast_eval = bool(c.get("fast_eval") and c.get("fixed_prompt"))
        if fast_eval:
            self._patch_fast_robot_planner()
        self.fast_eval = fast_eval
        robot = getattr(self.env, "robot", None)
        if self.env is not None:
            self.env.close_env(clear_cache=(c["trial"] % 5 == 0))
        task = c["task"]
        module = importlib.import_module(f"envs.{task}")
        cls = getattr(module, task)
        env = cls()
        if robot is not None:
            env.robot = robot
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
        self.setup_scene(env, c["trial"], seed, args)
        self.init_success_state(env, task, module)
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

    def advance(self, data):
        # Actuate every command with the vendor TOPP and success check. Collect
        # joint targets on every tick and render only at the requested boundaries.
        commands, stride = data["actions"], data["stride"]
        offset = data.get("offset", 0)
        if not 0 <= offset < stride or len(commands) < 1:
            raise ValueError("Invalid RoboTwin chunk")
        states, frames = [], []
        env = self.env
        for i, command in enumerate(commands, 1):
            # TOPP can make many physics substeps. Between observations only
            # camera poses are dirty. Retain every light update when animated.
            render = env._update_render
            if not env.crazy_random_light and not env.render_freq:
                env._update_render = lambda render=render: render() if env.eval_success else None
            orig_check = env.check_success
            if getattr(self, "fast_eval", False):
                # Throttle expensive 250Hz contact scans inside TOPP substeps to every 10th substep,
                # and ALWAYS evaluate check_success() at the end of every 50Hz control tick!
                sub_cnt = [0]

                def _throttled_check(orig=orig_check, cnt=sub_cnt):
                    cnt[0] += 1
                    if cnt[0] % 10 != 0:
                        return False
                    return orig()

                env.check_success = _throttled_check
            try:
                env.take_action(np.asarray(command), action_type="qpos")
            finally:
                env._update_render = render
                env.check_success = orig_check
            if getattr(self, "fast_eval", False) and not env.eval_success:
                if orig_check():
                    env.eval_success = True
            success = bool(env.eval_success)
            done = success or env.take_action_cnt >= env.step_lim
            if done or i == len(commands) or (offset + i) % stride == 0:
                observation = self.pack()
                frames.append(observation["images"])
                states.append(observation["state"])
            else:
                robot = env.robot
                states.append(
                    np.asarray(
                        robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), np.float32
                    )
                )
                if env.crazy_random_light:
                    env._update_render()
            if done:
                break
        return dict(
            **observation,
            states=np.stack(states),
            frames=frames,
            success=success,
            done=done,
            executed=len(states),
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
