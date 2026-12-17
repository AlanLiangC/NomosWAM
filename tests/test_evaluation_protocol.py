"""Regression checks for the LIBERO camera, action and video clocks."""

import json
from types import SimpleNamespace

import av
import numpy as np
import pytest

from nomoswam.data.samples import compose
from nomoswam.evaluation import client, metrics, worker
from nomoswam.evaluation.fast_libero import assignments, execute
from nomoswam.evaluation.simulator import Libero
from nomoswam.orchestration import dispatch, store
from nomoswam.semantic import feedback, frames, paired


@pytest.mark.parametrize(
    "bench,op,failure,restarts,success",
    [
        ("robotwin", "reset", "expert", 1, True),
        ("robotwin", "reset", "persistent", 1, False),
        ("robotwin", "reset", "unrelated", 0, False),
        ("robotwin", "step", "expert", 0, False),
        ("libero", "reset", "expert", 0, False),
    ],
)
def test_expert_reset_retry_is_restricted_to_the_same_reservation(bench, op, failure, restarts, success):
    sim = object.__new__(client.Simulator)
    sim.benchmark = bench
    calls = []
    message = "in feasible_scene\nmat2quat\nLinAlgError: Eigenvalues did not converge"
    if failure == "unrelated":
        message = "LinAlgError: Eigenvalues did not converge"
    request = {"task": "place_empty_cup", "scene_seed": 4300001}

    def send(action, value):
        calls.append((action, dict(value)))
        if len(calls) == 1 or failure == "persistent":
            return {"error": message}
        return {"ok": True}

    sim._request = send
    sim.close = lambda: calls.append("close")
    sim._start = lambda: calls.append("start")
    if success:
        assert sim.request(op, request) == {"ok": True, "expert_restarts": 1}
    else:
        with pytest.raises(RuntimeError, match="Eigenvalues"):
            sim.request(op, request)
    assert calls == [(op, request)] + ["close", "start", (op, request)] * restarts


def test_wam_worker_and_report_reserve_renderer_space(monkeypatch):
    monkeypatch.setitem(dispatch.EVAL["robotwin"], "envs_per_gpu", 3)
    assert [dispatch.robotwin_lanes(n) for n in (0, 1, 2)] == [3, 2, 1]
    monkeypatch.setitem(dispatch.EVAL["robotwin"], "envs_per_gpu", 1)
    assert dispatch.robotwin_lanes(1) == 1


def test_native_resolution_even_on_cache_hits(monkeypatch, tmp_path):
    monkeypatch.setattr(client, "task_labels", lambda bench: {"libero_goal/3": "test"})
    monkeypatch.setattr(frames, "location", lambda b, suite: tmp_path / suite)
    features = {"observation.images." + c: {"shape": [512, 512, 3]} for c in ("image", "wrist_image")}
    monkeypatch.setattr(frames, "read", lambda _: {"fps": 20, "features": features})
    frames.check_protocol()
    cfg = {"benchmark": "libero", "preset": "full", "seed": 42, "instruction": "unseen"}
    official = client.scene(cfg, "libero_goal", "libero_goal/3", 7)
    training = feedback.reset_config("libero_goal/3", "test", 123)
    assert official["render_size"] == training["render_size"] == 512
    assert official["settle"] == training["settle"] == 30
    assert official["trial"] == 7 and not official["dev"] and training["dev"]
    rgb = np.random.default_rng(0).integers(0, 256, (2, 512, 512, 3), dtype=np.uint8)
    np.testing.assert_array_equal(np.concatenate(frames.render(rgb), axis=1), compose(rgb, "libero"))
    features["observation.images.wrist_image"]["shape"] = [256, 256, 3]
    with pytest.raises(ValueError, match="wrist_image"):
        frames.check_protocol()


def test_camera_metadata_and_old_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(
        store,
        "models",
        lambda: {
            k: ({"benchmark": "libero", "variant": v}, None)
            for k, v in [("a", "Semantic"), ("b", "Semantic"), ("c", "B2")]
        },
    )
    monkeypatch.setattr(store, "tasks", lambda _: ["libero_goal/0"])
    full = store.submit(["a", "b"], preset="full")
    assert full["render_size"] == 512 and full["video_stride"] == 5
    assert store.submit(["a"])["video_stride"] == 1
    assert store.submit(["a", "c"], preset="full")["video_stride"] == 1
    legacy = store.decode({"config": json.dumps({"benchmark": "libero"})})
    assert legacy["render_size"] == 256 and legacy["video_stride"] == 1
    assert "render_size" not in store.decode({"config": json.dumps({"benchmark": "robotwin"})})


@pytest.mark.parametrize("field", ["layout_hash", "observation_hash", "initial_hash"])
def test_reject_unpaired_resets_before_policy(field):
    cfg = {"task": "libero_10/1", "trial": 6, "language": "task", "scene_seed": 42, "render_size": 512}
    obs = {
        "instruction": "task",
        "scene_seed": 42,
        "render_size": 512,
        "layout_hash": "a",
        "observation_hash": "b",
        "state": np.zeros(8),
        "scene_state": np.zeros(3),
    }
    attempts = []

    def request(op, c):
        assert op == "reset" and c["trial"] == 6 and c["scene_seed"] == 42
        attempts.append(c.get("rebuild", False))
        return obs

    sim = SimpleNamespace(request=request)
    _, identity, _ = worker.checked_reset(sim, cfg, None)
    bad = {**identity, field: "changed"}
    with pytest.raises(ValueError, match="reproduce"):
        worker.checked_reset(sim, cfg, bad)
    assert attempts == [False, False] + [True] * (31 if field == "observation_hash" else 2)
    row = {"suite": "libero_10", "task": cfg["task"], "trial": 6, "success": True}
    with pytest.raises(ValueError, match="initial"):
        metrics.compare([{**row, **identity, "arm": "A"}, {**row, **bad, "arm": "B"}])
    assert (
        paired.summary([[{"hash": "q", "observation_hash": h} for h in ("a", "b")]])["excluded_scenes"]
        == 1
    )


def test_assignments_cover_pairs_and_single_missing_arm():
    j = {
        "checkpoints": ["v1", "v2"],
        "trials": 50,
        "id": "job",
        "cases": [("libero_goal", f"t{i}") for i in range(40)],
    }
    completed = {"job-00000", "job-00001", "job-00002"}
    ids = [i for rank in range(8) for group in assignments(j, rank, 8, completed) for i in group]
    assert sorted(ids) == list(range(1, 2000))


@pytest.mark.parametrize(
    "stride,last,success", [(5, 13, True), (1, 13, True), (5, 17, False), (5, 20, False)]
)
def test_video_timestamps_and_complete_controls(tmp_path, stride, last, success):
    def image(k):
        return np.full((2, 24, 24, 3), k, np.uint8)

    seeds = []

    def policy(rgb, q, ctx, seed):
        seeds.append(seed)
        assert rgb[0, 0, 0] == q[0] == seed - 42
        return np.full((10, 7), q[0], np.float32)

    count = 0

    def request(op, command):
        nonlocal count
        assert op == "advance" and command["stride"] == stride
        n = min(len(command["actions"]), last - count)
        assert n == len(command["actions"]) or success
        prev = count
        count += n
        ticks = list(range(prev + stride, count, stride)) + [count]
        states = np.repeat(np.arange(prev + 1, count + 1)[:, None], 8, axis=1)
        return {
            "frames": [image(k) for k in ticks],
            "states": states,
            "state": states[-1],
            "executed": n,
            "done": success and count == last,
            "success": success and count == last,
        }

    ep = {"fps": 20, "limit": 400 if success else last, "scene_seed": 42}
    obs = {"images": image(0), "state": np.zeros(8)}
    result, states, actions, latency, ticks = execute(
        SimpleNamespace(request=request), policy, None, obs, ep, tmp_path, stride, None
    )
    assert seeds == [42, 52] and len(latency) == 2 and result["success"] == success
    assert len(actions) == last and [s[0] for s in states] == list(range(last + 1))
    assert ticks == list(range(0, last, stride)) + [last]
    with av.open(str(tmp_path / "video.mp4")) as f:
        assert [float(frame.pts * frame.time_base) * 20 for frame in f.decode(video=0)] == pytest.approx(
            ticks
        )


def test_native_sensors_restored_on_error():
    def sensor(cache):
        return np.ones((4, 4, 3), np.uint8)

    sensor.__modality__ = "image"
    cameras = {
        k: SimpleNamespace(_sensor=sensor, name=k)
        for k in ("agentview_image", "robot0_eye_in_hand_image")
    }

    def step(_):
        assert all(cam._sensor is not sensor for cam in cameras.values())
        raise RuntimeError("simulation stopped")

    sim = Libero.__new__(Libero)
    sim.env = SimpleNamespace(env=SimpleNamespace(_observables=cameras), step=step)
    with pytest.raises(RuntimeError, match="simulation stopped"):
        list(sim._steps([[0], [1]], 2))
    assert all(cam._sensor is sensor for cam in cameras.values())


def test_paired_rates_exclude_only_unfinished_trials():
    row = {
        "suite": "libero_goal",
        "task": "libero_goal/1",
        "scene_seed": 42,
        "instruction": "goal",
        "trial": 0,
    }
    first = dict(row, arm="A", success=False)
    stats = metrics.compare(
        [first, dict(row, arm="B", success=True), dict(first, trial=1, success=True)]
    )
    assert stats["models"]["A"]["success"] == 0.5
    assert stats["paired"]["A"] == 0 and stats["paired"]["B"] == 1 and stats["paired"]["gain"] == 1


def test_simulator_does_not_accumulate_fixture_samplers():
    # A hard reset in LIBERO's BDDLBaseDomain appends to this list *before* sampling
    # fixtures. Extra samplers consume the random stream even when state is restored.
    base = SimpleNamespace(object_property_initializers=["first"])
    model = SimpleNamespace(body_pos=np.zeros((1, 3)), body_quat=np.zeros((1, 4)))
    lengths = []

    def reset():
        base.object_property_initializers.append("appended")
        lengths.append(len(base.object_property_initializers))
        model.body_pos[:] = len(base.object_property_initializers)

    sim = Libero.__new__(Libero)
    sim.env = SimpleNamespace(
        env=base,
        sim=SimpleNamespace(model=model),
        reset=reset,
        seed=lambda _: None,
        set_init_state=lambda state: state,
        get_sim_state=lambda: np.zeros(2),
    )
    sim.initial_samplers = tuple(base.object_property_initializers)
    sim.task, sim.instruction, sim.render_size = "libero_10/1", "test", 512
    sim.states = [np.zeros(8)]
    sim.pack = lambda obs: {"state": obs, "images": np.zeros((2, 512, 512, 3), np.uint8)}
    cfg = {
        "scene_seed": 42,
        "settle": 0,
        "language": "test",
        "task": sim.task,
        "render_size": 512,
        "limit": 700,
        "dev": False,
        "trial": 0,
    }
    rows = [sim.reset(cfg) for _ in range(3)]
    assert lengths == [2, 2, 2] and len({r["layout_hash"] for r in rows}) == 1


def test_nonfinite_gripper_cannot_become_an_open_command():
    actions = np.zeros((10, 7), np.float32)
    actions[0, -1] = np.nan
    with pytest.raises(FloatingPointError):
        feedback.commands(actions, {})


def test_duplicate_result_cannot_silently_replace_a_failure():
    row = {"suite": "suite", "task": "task", "trial": 1, "arm": "A", "success": False}
    with pytest.raises(ValueError, match="Duplicate"):
        metrics.compare([row, dict(row, success=True)])
