"""Semantic policy decision chunks with complete control traces and timed video samples."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from fractions import Fraction
from queue import Empty, Queue
from threading import Event, Lock
from time import monotonic

import av
import numpy as np
import torch

from nomoswam.config import BENCH, EVAL
from nomoswam.data.samples import compose
from nomoswam.evaluation.client import Simulator
from nomoswam.semantic.frames import HORIZON


class Recorder:
    """Each video timestamp is the actual simulator tick, including early success."""

    def __init__(self, folder, fps, stride, bench="libero"):
        self.video = av.open(str(folder / "video.mp4"), "w", options={"movflags": "+faststart"})
        self.stream = self.video.add_stream("libx264", rate=Fraction(fps, stride))
        self.stream.height, self.stream.width = BENCH[bench]["size"]
        self.stream.pix_fmt = "yuv420p"
        self.stream.thread_count = 1
        self.stream.options = {"preset": "veryfast", "crf": "17", "bf": "0"}
        self.tick = Fraction(1, fps)
        self.stream.codec_context.time_base = self.tick
        self.steps = []

    def write(self, image, step):
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts = step
        frame.time_base = self.tick
        self.steps.append(step)
        for pkt in self.stream.encode(frame):
            self.video.mux(pkt)

    def close(self):
        try:
            for pkt in self.stream.encode():
                self.video.mux(pkt)
        finally:
            self.video.close()


def execute(sim, policy, ctx, obs, ep, folder, stride, preview):
    """Run every action and retain every proprioceptive sample. Thin video only."""
    bench = getattr(policy, "bench", "libero")
    rt = bench == "robotwin"
    forecast = (
        getattr(policy, "forecast", HORIZON * policy.codec.spacing) if rt else EVAL["libero"]["replan"]
    )
    blend = rt and getattr(policy, "execution", "chunk") == "overlap"
    horizon = 10 if blend else getattr(policy, "replan", forecast)
    previous = None
    if (
        stride < 1
        or not 0 < horizon <= forecast
        or (not rt and (horizon != HORIZON or horizon % stride))
    ):
        raise ValueError("Invalid recording interval or policy horizon")
    actions, states, latency = [], [obs["state"].tolist()], []
    last = 0
    with closing(Recorder(folder, ep["fps"], stride, bench)) as video:
        image = compose(obs["images"], bench)
        video.write(image, 0)
        while len(actions) < ep["limit"]:
            step = len(actions)
            if preview and (step == 0 or monotonic() - last >= 0.25):
                preview(image, {**ep, "step": step, "latency": latency[-1:]})
                last = monotonic()
            start = monotonic()
            kw = (
                {"history": states}
                if rt and getattr(getattr(policy, "net", None), "motion", None) is not None
                else {}
            )
            chunk = policy(
                obs["images"] if rt else image, obs["state"], ctx, ep["scene_seed"] + step, **kw
            )
            latency.append(round(1000 * (monotonic() - start), 3))
            if chunk.shape != (forecast, BENCH[bench]["action_dim"]) or not np.isfinite(chunk).all():
                raise ValueError("Invalid action chunk")
            if blend:
                from nomoswam.semantic.rt_policy import overlapping

                chunk, previous = overlapping(chunk, previous), chunk
            command = chunk[: min(horizon, ep["limit"] - step)]
            packet = {"actions": command, "stride": stride}
            if step % stride:
                packet["offset"] = step % stride
            obs = sim.request("advance", packet)
            n = obs["executed"]
            # A planning boundary (e.g. 24) need not be a video tick (e.g. 20/30).
            ticks = [*range(step + stride - step % stride, step + n, stride), step + n]
            if (
                not 0 < n <= len(command)
                or (n < len(command) and not obs["done"])
                or obs["states"].shape != (n, BENCH[bench]["state_dim"])
                or len(obs["frames"]) != len(ticks)
                or not np.isfinite(obs["states"]).all()
            ):
                raise ValueError("Simulator returned a malformed trace")
            actions.extend(command[:n].tolist())
            states.extend(obs["states"].tolist())
            for tick, frames in zip(ticks, obs["frames"], strict=True):
                image = compose(frames, bench)
                if tick % stride == 0 or obs["done"] or tick == ep["limit"]:
                    video.write(image, tick)
            if obs["done"]:
                break
    if rt:
        if not obs["done"] or (not obs["success"] and len(actions) != ep["limit"]):
            raise ValueError("RoboTwin terminated outside its protocol")
        ep.update(
            action_mode=policy.codec.mode,
            spacing=policy.codec.spacing,
            replan=horizon,
            execution="overlap" if blend else "chunk",
        )
    ep["video_stride"] = stride
    return obs, states, actions, latency, video.steps


def assignments(job, rank, world, completed):
    """Keep A/B on the same lane. Group trials for simulator reuse, long tasks first."""
    n = len(job["checkpoints"])
    pending = defaultdict(list)
    if job.get("benchmark") == "robotwin" and job["preset"] == "full":
        # A complete round covers both suites before repeating any task. Rotate
        # ownership by trial so that all ranks get every task over a full run.
        # Keep original job indices for retries, artifact paths and A/B pairing.
        cases = sorted(enumerate(job["cases"]), key=lambda x: (x[1][1], x[1][0]))
        return [
            [i]
            for trial in range(job["trials"])
            for order, (case, _) in enumerate(cases)
            if (order + trial) % world == rank
            for i in [case * job["trials"] + trial]
            if any(f"{job['id']}-{i * n + side:05d}" not in completed for side in range(n))
        ]
    for i in range(rank, len(job["cases"]) * job["trials"], world):
        if any(f"{job['id']}-{i * n + side:05d}" not in completed for side in range(n)):
            pending[i // job["trials"]].append(i)
    order = sorted(pending, key=lambda case: job["cases"][case][0] != "libero_10")
    return [pending[k] for k in order]


def parallel(job, rank, world, completed, policies, text, evaluate, initial):
    """One policy copy per GPU, multiple independent simulator processes feeding it."""
    from nomoswam.semantic.paired import run_checks

    groups = assignments(job, rank, world, completed)
    bench = job["benchmark"]
    checks = bench == "libero" and job["preset"] == "full" and (job["auto"] or len(policies) == 2)
    if not groups and not checks:
        return
    lanes = min(EVAL[bench]["envs_per_gpu"], max(1, sum(map(len, groups))))
    # Reserve renderer memory on the 48 GiB workers, especially for two 6B
    # policies that may be evaluated together on previously unseen instructions.
    n_wam = sum(hasattr(policy, "wam") for policy in policies)
    if n_wam:
        from nomoswam.orchestration.dispatch import robotwin_lanes

        lanes = min(lanes, robotwin_lanes(n_wam))
    if len(groups) < lanes:
        # A web request can select just one task with many trials.
        groups = [[i] for group in groups for i in group]
    work = Queue()
    for group in groups:
        work.put(group)
    if checks:
        for arm in range(len(policies)):
            work.put(arm)
    failed = Event()
    recycle = Lock()
    torch.cuda.synchronize()

    def lane(number):
        try:
            with ExitStack() as scope:
                sim = scope.enter_context(closing(Simulator(bench)))
                while not failed.is_set():
                    try:
                        item = work.get_nowait()
                    except Empty:
                        break
                    if isinstance(item, int):
                        run_checks(
                            job,
                            rank,
                            world,
                            sim,
                            policies[item],
                            text,
                            initial,
                            arm="AB"[item] if len(policies) == 2 else None,
                        )
                    else:
                        for i in item:
                            if failed.is_set():
                                break
                            evaluate(sim, i, number == 0)
                            # A single evaluate() finishes both policies on this seed.
                            # SAPIEN's renderer retains assets across unrelated scenes.
                            # Release one child at a time without reloading the policies.
                            if bench == "robotwin" and not work.empty() and not failed.is_set():
                                with recycle:
                                    free, total = torch.cuda.mem_get_info()
                                    if free < total // 5:
                                        print(f"Recycle simulator {number} at {free >> 20} MiB free")
                                        scope.close()
                                        sim = scope.enter_context(closing(Simulator(bench)))
        except BaseException:
            failed.set()
            raise

    with ThreadPoolExecutor(lanes) as pool:
        list(pool.map(lane, range(lanes)))
