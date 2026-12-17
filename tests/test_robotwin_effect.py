"""RoboTwin adapter and end-to-end evaluation invariants for the shared Effect model."""

from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from nomoswam.config import BENCH, atomic, read
from nomoswam.evaluation import worker
from nomoswam.evaluation.fast_libero import execute
from nomoswam.orchestration import store
from nomoswam.semantic import rt_config, rt_data, rt_frames
from nomoswam.semantic.effect import EffectModel
from nomoswam.semantic.rt_screen import aggregate
from nomoswam.semantic.train import checkpoint


def stats():
    return {
        "state": {"mean": [0.3] * 14, "std": [0.5] * 14},
        "action": {
            "min": [-2.0] * 6 + [0.0] + [-2.0] * 6 + [0.0],
            "max": [2.0] * 6 + [1.0] + [2.0] * 6 + [1.0],
        },
    }


def views():
    return [np.full((240, 320, 3), k, np.uint8) for k in (11, 33, 77)]


@pytest.mark.parametrize("mode", ["absolute", "relative"])
@pytest.mark.parametrize("spacing", [1, 2])
def test_continuous_joint_roundtrip_and_cadence(mode, spacing):
    codec = rt_data.JointCodec(stats(), mode, spacing)
    q = np.linspace(0.1, 0.9, 14, dtype=np.float32)
    a = q[None] + np.arange(10, dtype=np.float32)[:, None] * 0.01
    a[:, 6] = 0.2
    a[:, 13] = 0.85
    enc = codec.encode(q, a)
    np.testing.assert_allclose(enc[:, 6], -0.6)
    np.testing.assert_allclose(enc[:, 13], 0.7)
    out = codec.commands(q, enc)
    assert out.shape == (10 * spacing, 14)
    np.testing.assert_allclose(out[spacing - 1 :: spacing], a, atol=1e-6)
    if spacing == 2:
        np.testing.assert_allclose(out[::2], (np.vstack([q, a[:-1]]) + a) / 2, atol=1e-6)
    if mode == "relative":
        assert enc[0, 0] == 0 and enc[0, 7] == 0


def test_camera_order_and_episode_boundaries(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="wrist"):
        rt_frames.pack(views()[:2])
    img = rt_frames.pack(views())
    assert img.shape == (2, 160, 160, 3)
    assert (img[0] == 11).all() and (img[1, :80] == 33).all() and (img[1, 80:] == 77).all()
    monkeypatch.setattr(rt_data, "root", lambda doc: tmp_path)
    eps = [{"id": i, "length": n, "instruction": str(i)} for i, n in enumerate([26, 21])]
    for e in eps:
        n = e["length"]
        q = np.tile(np.arange(n, dtype=np.float32)[:, None] / 100, (1, 14)) + e["id"] * 0.5
        f = rt_frames.path(tmp_path, e)
        f.parent.mkdir(exist_ok=True)
        with f.open("wb") as stream:
            np.repeat(img[None], rt_frames.frame_count(e), axis=0).tofile(stream)
            np.stack([q, q + 0.01]).tofile(stream)
        assert rt_frames.valid(f, e)
    data = rt_data.RoboTwinData(
        {"stats": stats()}, eps, "cpu", {"0": 4, "1": 8}, {"action_mode": "relative", "spacing": 2}
    )
    assert data.start.tolist() == [0, 1, 6] and data.task.tolist() == [4, 4, 8]
    batch = data.batch(torch.arange(3))
    assert batch["next_mask"].sum(1).tolist() == [3, 0, 0]
    deltas = data.deltas(torch.tensor([0, 1, 2, 6]))
    assert torch.all(deltas[[0, 3]] == 0)
    torch.testing.assert_close(deltas[1, :, 0], torch.tensor([0.05, 0.05]))
    torch.testing.assert_close(deltas[2, :, 0], torch.tensor([0.05, 0.10]))
    q = batch["q"].numpy() * data.codec.scale + data.codec.center
    decoded = data.codec.decode(q[:, 0], batch["a"].numpy())
    np.testing.assert_allclose(decoded[:, -1], q[:, 1], atol=1e-6)
    np.testing.assert_allclose(decoded[0, :, 0], np.arange(1, 11) * 0.02, atol=1e-6)


def test_model_and_deployed_policy_use_identical_adapters(tmp_path):
    cfg = rt_config.plan()[3]
    net = EffectModel(cfg).eval()
    x = torch.randn(3, 526)
    text = torch.randn(3, 4096)
    a = torch.randn(2, 3, 10, 14, requires_grad=True)
    net.score(x, text, a).sum().backward()
    assert a.grad.abs().sum() > 0
    assert all(v.grad is None for v in net.parameters())
    checkpoint(
        tmp_path,
        cfg,
        {"hash": "example", "stats": stats()},
        10,
        10,
        net,
        torch.optim.SGD(net.parameters(), lr=0.1),
        True,
        ema=net,
    )
    meta = read(tmp_path / "progress.json")
    assert meta["benchmark"] == "robotwin" and meta["joint_codec"] == {"mode": "relative", "spacing": 2}
    deployed = worker.Policy((meta, tmp_path / "checkpoints" / meta["tag"]), device="cpu")
    q = np.linspace(0, 1, 14, dtype=np.float32)
    cmd = deployed(views(), q, text, 42)
    assert cmd.shape == (20, 14) and np.isfinite(cmd).all()
    assert ((cmd[:, [6, 13]] >= 0) & (cmd[:, [6, 13]] <= 1)).all()


def test_native_chunk_preserves_terminal_control_and_video_time(tmp_path):
    class Policy:
        codec = SimpleNamespace(mode="absolute", spacing=2)
        bench = "robotwin"

        def __call__(self, images, q, ctx, seed):
            assert len(images) == 3 and seed == 42
            return np.ones((20, 14), np.float32)

    def request(op, data):
        assert op == "advance" and data["stride"] == 10 and data["actions"].shape == (20, 14)
        return {
            "executed": 13,
            "states": np.ones((13, 14)),
            "frames": [views(), views()],
            "state": np.ones(14),
            "done": True,
            "success": True,
        }

    ep = {"limit": 400, "fps": 50, "scene_seed": 42}
    obs = {"state": np.zeros(14), "images": views()}
    result, states, actions, latency, steps = execute(
        SimpleNamespace(request=request), Policy(), None, obs, ep, tmp_path, 10, None
    )
    assert result["success"] and len(states) == 14 and len(actions) == 13 and len(latency) == 1
    assert steps == [0, 10, 13] and ep["replan"] == 20
    with av.open(str(tmp_path / "video.mp4")) as stream:
        assert [round(f.time * 50) for f in stream.decode(video=0)] == steps


def test_paired_screen_requires_exact_identity_and_prioritizes_real_success(tmp_path):
    jobs = rt_config.plan()[:3]
    for i, j in enumerate(jobs):
        j["tasks"] = ["click_bell"]
        folder = tmp_path / j["arm"]
        atomic(folder / "heldout.json", {"joint_mae": [0.01, 0.08, 0.05][i]})
        for s in BENCH["robotwin"]["suites"]:
            row = {
                "task": "click_bell",
                "suite": s,
                "arm": j["arm"],
                "success": i != 0,
                "identity": {"scene_seed": 99},
            }
            file = folder / "rollouts" / f"{s}.json"
            atomic(file, row)
    assert aggregate(tmp_path, jobs)["selected"] == "relative-1"
    atomic(file, dict(row, identity={"scene_seed": 102}))
    with pytest.raises(ValueError, match="Unmatched"):
        aggregate(tmp_path, jobs)


def test_full_plan_counts_both_suites(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(store, "tasks", lambda bench: [str(i) for i in range(50)])
    monkeypatch.setattr(
        store, "models", lambda: {"rt": ({"variant": "Semantic", "benchmark": "robotwin"}, None)}
    )
    job = store.submit(["rt"], preset="full", auto=True)
    assert job["total"] == 10000 and len(job["cases"]) == 100 and job["instruction"] == "unseen"
    assert "render_size" not in job and job["video_stride"] == 10


def test_randomized_clutter_bounds_do_not_accumulate_across_seeds_or_tasks():
    from nomoswam.evaluation.simulator import RoboTwin

    class Task:
        def __init__(self, offset):
            self.offset = offset

        def get_cluttered_table(self, xlim, ylim, zlim):
            xlim[0] += self.offset
            xlim[1] += self.offset
            self.bounds = (xlim, ylim, zlim)

        def setup_demo(self, **kwargs):
            self.get_cluttered_table()

    args = {"domain_randomization": {"cluttered_table": True}}
    shifted = Task(0.3)
    standard = Task(0.0)
    for task in (shifted, shifted, standard, shifted, standard):
        RoboTwin.setup_scene(task, 0, 4300000, args)
        np.testing.assert_allclose(task.bounds[0], np.array([-0.59, 0.59]) + task.offset)
        assert task.bounds[1:] == ([-0.34, 0.34], [0.741])
        assert "get_cluttered_table" not in vars(task)


def test_infeasible_alarm_contact_retries_only_before_acting():
    from nomoswam.evaluation.simulator import RoboTwin

    class Expert:
        plan_success = True
        closed = 0

        def setup_demo(self, seed, **kwargs):
            self.seed = seed

        def get_grasp_pose(self):
            return None if self.seed == 100 else [1, 2, 3, 4]

        def play_once(self):
            return self.get_grasp_pose()[:3]

        def check_success(self):
            return True

        def close_env(self):
            self.closed += 1

    sim = RoboTwin.__new__(RoboTwin)
    sim.unstable = ArithmeticError
    env = Expert()
    args = {"task_name": "click_alarmclock"}
    assert sim.feasible_scene(env, 0, 100, args) == (101, [1, 2, 3])
    assert env.closed == 2 and "get_grasp_pose" not in vars(env)
    env.play_once = lambda: 1 + None
    with pytest.raises(TypeError):
        sim.feasible_scene(env, 0, 100, args)
    assert env.closed == 3 and "get_grasp_pose" not in vars(env)
    env.play_once = lambda: env.get_grasp_pose()[:3]
    env.get_grasp_pose = lambda: None
    with pytest.raises(RuntimeError, match="reserved interval"):
        sim.feasible_scene(env, 0, 200, args)
    assert env.seed == 299 and env.closed == 103


def test_dustbin_rejects_a_failed_expert_plan_without_suppressing_index_errors():
    from nomoswam.evaluation.simulator import RoboTwin

    class Expert:
        def setup_demo(self, seed, **kwargs):
            self.plan_success = True
            self.seed = seed

        def grasp_actor(self):
            return ("left", [1]) if self.plan_success else (None, [])

        def play_once(self):
            self.plan_success = self.seed != 101
            return self.grasp_actor()[1][0]

        def check_success(self):
            return self.plan_success

        def close_env(self):
            pass

    sim = RoboTwin.__new__(RoboTwin)
    sim.unstable = ArithmeticError
    env = Expert()
    args = {"task_name": "put_bottles_dustbin"}
    assert sim.feasible_scene(env, 0, 101, args) == (102, 1)
    assert "grasp_actor" not in vars(env)
    env.grasp_actor = lambda: ("left", [])
    with pytest.raises(IndexError):
        sim.feasible_scene(env, 0, 103, args)


@pytest.mark.parametrize("sign", [-1, 1])
def test_fixed_replay_initializes_native_success_fields_without_expert(monkeypatch, sign):
    from nomoswam.evaluation import simulator

    class Task:
        step_lim = 500

        def setup_demo(self, **kwargs):
            pose = SimpleNamespace(p=[sign * 0.2, 0, 0.83], q=[sign])
            self.object = self.laptop = SimpleNamespace(get_pose=lambda: pose)
            self.scene = SimpleNamespace(get_all_actors=list)

        def set_instruction(self, instruction):
            self.instruction = instruction

    module = SimpleNamespace(
        open_laptop=Task,
        place_object_scale=Task,
        put_object_cabinet=Task,
        get_face_prod=lambda q, a, b: q[0],
        ArmTag=str,
    )
    monkeypatch.setattr(simulator, "importlib", SimpleNamespace(import_module=lambda _: module))
    for task in ("open_laptop", "place_object_scale", "put_object_cabinet"):
        sim = simulator.RoboTwin.__new__(simulator.RoboTwin)
        sim.env = None
        sim.options = lambda _: {}
        sim.pack = dict
        sim.reset({"task": task, "trial": 0, "scene_seed": 123, "fixed_prompt": "fixed"})
        assert sim.env.instruction == "fixed"
        left = sign > 0 if task == "open_laptop" else sign < 0
        assert sim.env.arm_tag == ("left" if left else "right")
        if task == "put_object_cabinet":
            assert sim.env.origin_z == 0.83


@pytest.mark.parametrize("all_tasks", [False, True])
def test_recovery_panel_requires_complete_matched_trials(tmp_path, all_tasks):
    from nomoswam.semantic import rt_pairs as pairs

    seed = 1850 if all_tasks else 1849
    spec = {"seed": seed, "all_tasks": all_tasks, "min_net_wins": 3, "max_suite_loss": 1}
    cases = pairs.panel(all_tasks)
    assert len(set(cases)) == len(cases) == (100 if all_tasks else 48)
    if all_tasks:
        assert len({(task, suite) for task, suite, _ in cases}) == 100
    for i, case in enumerate(cases):
        task, suite, trial = case
        for tag in (pairs.BASE, "other"):
            row = {
                "task": task,
                "suite": suite,
                "trial": trial,
                "seed": seed,
                "checkpoint": tag,
                "steps": 400,
                "limit": 400,
                "success": tag == "other" and i < 3,
                "identity": {
                    "instruction": "move",
                    "initial_hash": "x",
                    "scene_seed": (seed + 10001) * 100000 + trial * 100,
                },
            }
            file = pairs.path(tmp_path / tag, case)
            atomic(file, row)
    report = pairs.compare(tmp_path, "other", spec)
    assert len(report["tasks"]) == (50 if all_tasks else 12)
    assert report["passed"] and report["overall"]["wins"] == 3
    assert not pairs.compare(tmp_path, "other", dict(spec, min_net_wins=4))["passed"]
    row["identity"]["instruction"] = "different"
    atomic(file, row)
    with pytest.raises(ValueError, match="Mismatched"):
        pairs.compare(tmp_path, "other", spec)
    file.unlink()
    with pytest.raises(FileNotFoundError):
        pairs.compare(tmp_path, "other", spec)


def test_precision_loss_excludes_padding_and_recovers_the_old_default():
    p = EffectModel(rt_config.plan()[1]).policy
    c = torch.randn((4, 526 + 256))
    actions = torch.randn(4, 10, 14)
    mask = torch.arange(10)[None].expand(4, -1) < 5
    torch.manual_seed(7)
    baseline = p.imitation(c, actions, mask)
    torch.manual_seed(7)
    loss = p.imitation(c, actions, mask, precision=0.04)
    assert loss > baseline
    actions[:, 5:] = 12345
    torch.manual_seed(7)
    assert torch.equal(loss, p.imitation(c, actions, mask, precision=0.04))


def test_history_adapter_starts_exactly_at_source_and_uses_only_rollout_local_states():
    from nomoswam.semantic.rt_policy import predict

    cfg = dict(rt_config.plan()[3], motion=True)
    p = EffectModel(cfg).policy.eval()
    z = torch.randn(2, 526)
    assert torch.equal(p.with_history(z, torch.randn(2, 2, 14)), z)
    with pytest.raises(ValueError, match="trajectory-local"):
        predict(
            p,
            rt_data.JointCodec(stats(), "absolute", 2),
            views(),
            np.zeros(14, np.float32),
            torch.ones(4096),
            42,
            torch.device("cpu"),
        )
    seen = []
    p.motion.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
    hist = [np.full(14, 0.01 * i, np.float32) for i in range(21)]
    for h in (hist, hist[-1:]):
        predict(
            p,
            rt_data.JointCodec(stats(), "absolute", 2),
            views(),
            h[-1],
            torch.ones(4096),
            42,
            torch.device("cpu"),
            h,
        )
    torch.testing.assert_close(
        seen[0][0], torch.tensor(([0.4] * 6 + [0.8]) * 2 + ([0.8] * 6 + [1.6]) * 2)
    )
    assert not seen[1].count_nonzero()


def test_full_robotwin_schedule_rotates_tasks_and_retains_partial_pairs():
    from nomoswam.evaluation.fast_libero import assignments

    j = {
        "benchmark": "robotwin",
        "id": "j",
        "preset": "full",
        "trials": 100,
        "checkpoints": ["v1", "v2"],
        "cases": [(s, str(t)) for s in ["demo_clean", "demo_randomized"] for t in range(50)],
    }
    done = {"j-00000", "j-00001", "j-00200"}
    shards = [assignments(j, r, 8, done) for r in range(8)]
    assert sorted(i for groups in shards for group in groups for i in group) == list(range(1, 10000))
    for groups in shards:
        trials = [i % 100 for group in groups for i in group]
        assert trials == sorted(trials)
        assert 11 <= trials.count(0) <= 13


def test_original_rollouts_reused_only_with_compatible_protocol(tmp_path, monkeypatch):
    from nomoswam.semantic import rt_pairs as pairs

    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(pairs, "RUNS", tmp_path)
    monkeypatch.setattr(store, "tasks", lambda b: ["click_alarmclock"])
    folder = tmp_path / "experiments" / "original" / "checkpoints" / "end"
    monkeypatch.setattr(
        store,
        "models",
        lambda: {
            k: ({"benchmark": "robotwin", "variant": "Semantic"}, folder)
            for k in [pairs.BASE, "candidate"]
        },
    )
    j = store.submit([pairs.BASE], preset="full")
    atomic(folder.parents[1] / "full.json", {pairs.BASE: j["id"]})
    eid = j["id"] + "-00095"
    row = {
        "id": eid,
        "job": j["id"],
        "task": "click_alarmclock",
        "suite": "demo_clean",
        "arm": "A",
        "trial": 95,
        "instruction": "ring",
        "scene_seed": 4309502,
        "initial_hash": "x",
        "steps": 73,
        "success": True,
        "limit": 400,
        "video_stride": 10,
    }
    source = tmp_path / "evaluations" / j["id"] / eid
    source.mkdir(parents=True)
    for artifact in ("trace.json", "video.mp4"):
        (source / artifact).write_bytes(b"artifact")
    store.record(j["id"], 95, row)
    new = store.submit([pairs.BASE, "candidate"], preset="full")
    for _ in range(2):
        pairs.reuse_original(new)
    (got,) = store.episodes(new["id"])
    assert got["id"] == new["id"] + "-00190" and got["reused_from"] == eid
    assert store.episodes(j["id"]) == [row] and store.job(new["id"])["done"] == 1
    assert (store.ep_dir(got["id"]) / "video.mp4").samefile(source / "video.mp4")
    with pytest.raises(ValueError, match="protocol"):
        pairs.reuse_original(dict(new, seed=43))


def test_overlap_matches_pilot_and_resets_between_parallel_rollouts(tmp_path):
    from nomoswam.semantic.rt_policy import overlapping

    class Controller:
        bench = "robotwin"
        codec = SimpleNamespace(mode="absolute", spacing=2)
        execution = "overlap"

        def __call__(self, images, state, ctx, seed):
            assert seed in (42, 52)
            return np.full((20, 14), 1 if seed == 42 else 3, dtype=np.float32)

    calls = []

    def request(op, data):
        assert op == "advance" and data["stride"] == 10
        a = data["actions"]
        assert a.shape == (10, 14)
        calls.append(a)
        return {
            "executed": 10,
            "states": a,
            "frames": [views()],
            "images": views(),
            "state": a[-1],
            "done": len(calls) % 2 == 0,
            "success": len(calls) % 2 == 0,
        }

    policy = Controller()
    for i in range(2):
        folder = tmp_path / str(i)
        folder.mkdir()
        ep = {"limit": 400, "fps": 50, "scene_seed": 42}
        obs = {"state": np.zeros(14), "images": views()}
        _, _, commands, _, ticks = execute(
            SimpleNamespace(request=request), policy, None, obs, ep, folder, 10, None
        )
        assert len(commands) == 20 and ticks == [0, 10, 20] and ep["replan"] == 10
        assert ep["execution"] == "overlap"
        np.testing.assert_allclose(calls[-2], 1)
        np.testing.assert_allclose(calls[-1][:, 0], np.linspace(1.3, 3, 10), atol=1e-6)
    with pytest.raises(ValueError):
        overlapping(calls[-1], None)


def test_low_memory_recycles_only_the_simulator_between_complete_pairs(monkeypatch):
    from nomoswam.evaluation import fast_libero as rollout

    log = []

    class Child:
        def __init__(self, bench):
            assert bench == "robotwin"
            log.append("open")

        def close(self):
            log.append("close")

    free = iter([19, 45])
    monkeypatch.setattr(rollout, "Simulator", Child)
    monkeypatch.setattr(rollout, "assignments", lambda *_: [[0], [1], [2]])
    monkeypatch.setitem(rollout.EVAL["robotwin"], "envs_per_gpu", 1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (next(free), 100))

    def evaluate(sim, i, preview):
        assert isinstance(sim, Child)
        log.extend([f"A{i}", f"B{i}"])

    job = {"benchmark": "robotwin", "preset": "full"}
    rollout.parallel(job, 0, 1, {}, [None, None], None, evaluate, None)
    assert log == ["open", "A0", "B0", "close", "open", "A1", "B1", "A2", "B2", "close"]


def test_coverage_report_excludes_partial_rounds_and_does_not_skip_missing_trials():
    from nomoswam.data.manifest import tasks
    from scripts.report_robotwin import covered_rounds, summarize

    cases = [[s, t] for s in BENCH["robotwin"]["suites"] for t in tasks("robotwin")]
    j = {
        "id": "report",
        "state": "running",
        "seed": 42,
        "preset": "full",
        "benchmark": "robotwin",
        "checkpoints": ["before", "after"],
        "trials": 100,
        "cases": cases,
    }
    rows = [
        {
            "arm": a,
            "suite": s,
            "task": t,
            "trial": i,
            "scene_seed": 4300000 + 100 * i,
            "steps": 32,
            "limit": 32,
            "success": False,
            "initial_hash": "h",
            "instruction": "lift",
        }
        for i in range(3)
        for s, t in cases
        for a in "AB"
    ]
    assert not covered_rounds(j, rows[1:])
    assert len(covered_rounds(j, rows[:200] + rows[201:])) == 200
    assert covered_rounds(j, rows) == rows
    with pytest.raises(ValueError):
        covered_rounds(j, rows + rows[:1])
    rows[1]["success"] = True
    rows[100]["success"] = True
    rows[201]["success"] = True
    result = summarize(j, rows[:202])
    assert result["observed"] == 202 and result["rounds"] == 1
    stats = result["paired"]
    assert stats["count"] == 100 and stats["successes"] == {"A": 1, "B": 1}
    assert (stats["wins"], stats["losses"], stats["ties"]) == (1, 1, 98)
    assert result["suites"]["demo_randomized"]["losses"] == 1
    assert result["task_groups"]["pilot"]["count"] == 24
    assert result["task_groups"]["other"]["count"] == 76
    assert "meets_targets" not in stats
    for field, value in (("scene_seed", 4300100), ("instruction", "drop"), ("limit", 33)):
        changed = {**rows[1], field: value}
        with pytest.raises(ValueError):
            summarize(j, [rows[0], changed, *rows[2:]])
