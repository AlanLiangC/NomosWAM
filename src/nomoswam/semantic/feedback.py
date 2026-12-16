"""Continuous train-only LIBERO sampling. A return is committed only for a completed episode."""

import copy
import json
import queue
import threading
import time
import traceback
from collections import defaultdict, deque
from contextlib import closing

import numpy as np
import torch

from nomoswam.config import EVAL
from nomoswam.data.manifest import task_labels
from nomoswam.data.samples import normalize
from nomoswam.evaluation.client import Simulator

from .data import TASKS
from .frames import HORIZON, render


def commands(normalized, stats):
    if not np.isfinite(normalized).all():
        # A NaN gripper value would otherwise pass the threshold as an open command.
        raise FloatingPointError("Non-finite semantic policy output")
    a = normalize(normalized, stats["action"], "libero", inverse=True)
    a[..., 6] = np.where(normalized[..., 6] > 0, -1.0, 1.0)
    return a


def reset_config(task, label, seed):
    suite = task.split("/")[0]
    return {
        "dev": True,
        "render_size": EVAL["libero"]["render_size"],
        "language": label,
        "scene_seed": seed,
        "settle": EVAL["libero"]["settle"],
        "suite": suite,
        "task": task,
        "limit": EVAL["libero"]["max_steps"][suite],
    }


def outcome_targets(obs, task, goal_indices):
    # Unknown predicates must never become negative labels.
    result = np.full(len(TASKS), -1, np.int8)
    result[task] = int(obs.get("success", False))
    if goal_indices:
        for name, reached in obs["outcomes"].items():
            result[goal_indices[name]] = int(reached)
        if "success" in obs and result[task] != obs["success"]:
            raise ValueError("Predicate and native success disagree")
    return result


@torch.inference_mode()
def episode(sim, config, stats, policy, text, device, stop, goal_indices=None):
    task = TASKS.index(config["task"])
    if config["suite"] != "libero_goal":
        goal_indices = None
    if goal_indices:
        config = dict(config, outcome_checks=True)
    obs = sim.request("reset", config)
    if obs["instruction"] != config["language"]:
        raise RuntimeError("Mismatched simulator instruction")
    generator = torch.Generator(device).manual_seed(config["scene_seed"])
    frames, states, actions, counts = [], [], [], []
    outcomes, hits = [], []
    seen = outcome_targets(obs, task, goal_indices) == 1
    left = config["limit"]
    while not stop.is_set():
        frames.append(render(obs["images"]))
        states.append(normalize(obs["state"], stats["state"], "libero"))
        if not left or obs.get("done"):
            break
        rgb = torch.as_tensor(frames[-1], device=device)[None]
        q = torch.as_tensor(states[-1], device=device)[None]
        noise = torch.randn((1, HORIZON, 7), device=device, generator=generator)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            a = policy(rgb, q, text[None], noise)[0].float().cpu().numpy()
        if not np.isfinite(a).all():
            raise FloatingPointError("Non-finite rollout")
        obs = sim.request("chunk", commands(a[:left], stats))
        k = int(obs["executed"])
        if not 1 <= k <= min(left, HORIZON) or (k < min(left, HORIZON) and not obs.get("done")):
            raise ValueError("Simulator returned an inconsistent action count")
        # Store only executed controls. The lengths are authoritative in all three losses.
        a[k:] = 0
        actions.append(a)
        counts.append(k)
        result = outcome_targets(obs, task, goal_indices)
        outcomes.append(result)
        hits.append((result == 1) & ~seen)
        seen |= result == 1
        left -= counts[-1]
    else:
        return None
    return {
        "rgb": np.stack(frames),
        "q": np.stack(states),
        "a": np.stack(actions),
        "full": np.array(counts) == HORIZON,
        "executed": np.array(counts),
        "outcomes": np.stack(outcomes),
        "hits": np.stack(hits),
        "y": bool(obs["success"]),
        "h": config["limit"] - np.arange(len(counts), dtype=np.float32) * HORIZON,
        "steps": config["limit"] - left,
    }


class Feedback:
    def __init__(self, cfg, rank, stats, texts, folder, step):
        self.cfg, self.stats, self.texts = cfg, stats, texts
        self.device = texts.device
        self.labels = task_labels("libero")
        self.goal_indices = {
            name: TASKS.index(k) for k, name in self.labels.items() if k.startswith("libero_goal/")
        }
        self.folder = folder / "feedback" / f"rank-{rank}"
        self.folder.mkdir(exist_ok=True, parents=True)
        self.history = defaultdict(lambda: deque(maxlen=cfg["recent_per_task"]))
        self.counts = np.zeros((len(TASKS), 2), np.int64)
        self.errors = queue.SimpleQueue()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.workers = []
        self.rng = np.random.default_rng(cfg["seed"] + rank + step * cfg["gpus"])
        self.next_episode = 0
        self.rank = rank
        self.trace = self.folder / "episodes.jsonl"
        if self.trace.exists():
            for line in self.trace.read_text().splitlines():
                record = json.loads(line)
                self.next_episode = max(self.next_episode, record["index"] + 1)
                if record["policy_step"] <= step:
                    self.counts[record["task"], int(record["y"])] += 1
            for file in sorted(self.folder.glob("*.npz"), key=lambda p: p.stat().st_mtime_ns):
                with np.load(file) as data:
                    if int(data["policy_step"]) <= step:
                        row = dict(data)
                        self.history[int(row["task"])].append(row)

    @torch.no_grad()
    def publish(self, policy, step):
        # Snapshot on the optimizer stream. Actors never read live training weights.
        snapshot = copy.deepcopy(policy).requires_grad_(False).eval()
        self.snapshot = (snapshot, step, torch.cuda.current_stream().record_event())

    def start(self):
        for i in range(self.cfg["actors_per_gpu"]):
            actor_id = self.rank + i * self.cfg["gpus"]
            thread = threading.Thread(target=self.collect, args=(actor_id,), daemon=True)
            self.workers.append(thread)
            thread.start()

    def collect(self, actor_id):
        try:
            torch.cuda.set_device(self.device)
            stream = torch.cuda.Stream(device=self.device)
            n = self.cfg["actors_per_gpu"] * self.cfg["gpus"]
            assigned = list(range(actor_id, len(TASKS), n))
            cycle = int(self.counts[assigned].sum())
            with torch.cuda.stream(stream), closing(Simulator("libero")) as sim:
                while not self.stop.is_set():
                    with self.lock:
                        index = self.next_episode
                        self.next_episode += 1
                    # Training resets do not use the official states or the development seed range.
                    seed = (
                        2_500_000_000 + self.cfg["seed"] * 1000000 + index * self.cfg["gpus"] + self.rank
                    )
                    task = assigned[cycle % len(assigned)]
                    cycle += 1
                    name = TASKS[task]
                    policy, step, ready = self.snapshot
                    stream.wait_event(ready)
                    t = time.monotonic()
                    row = episode(
                        sim,
                        reset_config(name, self.labels[name], seed),
                        self.stats,
                        policy,
                        self.texts[task],
                        self.device,
                        self.stop,
                        self.goal_indices,
                    )
                    if row is None:
                        return
                    row.update(task=task, policy_step=step)
                    self.commit(row, index, seed, time.monotonic() - t)
        except Exception:  # noqa: BLE001 - propagate actor failures to the DDP worker
            self.errors.put(traceback.format_exc())

    def commit(self, row, index, seed, elapsed):
        task = row["task"]
        # A per-task circular journal bounds storage even when sampling runs for days.
        with self.lock:
            slot = self.counts[task].sum() % self.cfg["recent_per_task"]
        dest = self.folder / f"{task}-{slot}.npz"
        tmp = dest.with_suffix(f".{index}.part")
        with tmp.open("wb") as f:
            np.savez(f, **row)
        tmp.replace(dest)
        info = {k: row[k] for k in ("task", "steps", "policy_step", "y")}
        info["terminal_steps"] = int(row["executed"][-1])
        info["achieved"] = np.flatnonzero(row["hits"].any(0)).tolist()
        info.update(index=index, seed=seed, seconds=elapsed, time=time.time())
        with self.lock:
            with self.trace.open("a") as f:
                f.write(json.dumps(info) + "\n")
            self.history[task].append(row)
            self.counts[task, int(row["y"])] += 1

    def state(self):
        if not self.errors.empty():
            raise RuntimeError(self.errors.get())
        with self.lock:
            recent = np.zeros_like(self.counts)
            for task, episodes in self.history.items():
                for ep in episodes:
                    recent[task, int(ep["y"])] += 1
            return torch.as_tensor(np.stack([self.counts, recent]), device=self.device)

    def sample(self):
        if not self.errors.empty():
            raise RuntimeError(self.errors.get())
        with self.lock:
            pool = [ep for rows in self.history.values() for ep in rows]
        if not pool:
            return None
        # Sample episodes before windows so long timeouts do not dominate successes.
        rows = [pool[i] for i in self.rng.integers(len(pool), size=self.cfg["replay_batch"])]
        samples, achieved = [], []
        for row in rows:
            hits = row["hits"]
            first = np.flatnonzero(hits.any(1))
            # Keep uniform decision-state coverage and include rare contact/release events.
            if len(first) and self.rng.random() < 0.5:
                i = self.rng.choice(first)
            else:
                i = self.rng.integers(len(row["a"]))
            samples.append((row, i))
            targets = np.flatnonzero(hits[i])
            achieved.append(self.rng.choice(targets) if len(targets) else -1)

        def array(k):
            if k == "achieved":
                return np.asarray(achieved, np.int64)
            if k in ("rgb", "q"):
                return np.stack([row[k][i : i + 2] for row, i in samples])
            if k in ("task", "y"):
                return np.asarray([row[k] for row in rows], np.int64 if k == "task" else np.float32)
            return np.stack([row[k][i] for row, i in samples])

        return {
            k: torch.from_numpy(array(k)).to(self.device, non_blocking=True)
            for k in ("rgb", "q", "a", "full", "h", "task", "y", "executed", "outcomes", "achieved")
        }

    def close(self):
        self.stop.set()
        for thread in self.workers:
            thread.join(timeout=25)
