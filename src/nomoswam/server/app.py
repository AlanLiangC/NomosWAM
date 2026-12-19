"""Local-only dashboard. No user-supplied paths, commands, uploads or model code."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from io import BytesIO
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from nomoswam.config import BENCH, EVAL, ROOT, RUNS, read
from nomoswam.data.manifest import load_manifest, task_labels, tasks
from nomoswam.evaluation.client import missing
from nomoswam.orchestration import dispatch, reports, store


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoints: list[str] = Field(min_length=1, max_length=2)
    preset: Literal["dev", "full", "custom"] = "custom"
    suites: list[str] | None = None
    selected: list[str] | None = None
    trials: int = Field(default=1, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=9999)
    instruction: Literal["seen", "unseen"] = "unseen"


def models():
    keys = (
        "id",
        "experiment",
        "benchmark",
        "variant",
        "stage",
        "step",
        "percent",
        "seed",
        "created",
        "validation",
        "smoke",
        "manifest",
    )
    return sorted(
        [{k: m.get(k) for k in keys} for m, _ in store.models().values()],
        key=lambda m: m.get("created") or 0,
        reverse=True,
    )


def benchmarks():
    return {
        k: {
            "suites": v["suites"],
            "tasks": tasks(k),
            "labels": task_labels(k),
            "protocol": EVAL[k],
            "missing": missing(k),
            "fps": v["fps"],
        }
        for k, v in BENCH.items()
    }


def snapshot():
    active = RUNS / "active.json"
    try:
        owner = read(active)
    except FileNotFoundError:
        owner = None
    jobs = store.jobs()
    for j in jobs:
        if j["state"] == "running":
            folder = RUNS / "evaluations" / j["id"]
            j["rate"] = store.recent_rate(j["id"])
            j["live"] = {
                x.stem: dict(read(x), published=x.stat().st_mtime) for x in folder.glob("*-?.json")
            }
    return {"jobs": jobs, "runs": reports.runs(), "active": owner, "models": models()}


@lru_cache(maxsize=2)
def examples(bench):
    return {e["task"]: e for e in load_manifest(bench, 10)["train"]}


@lru_cache(maxsize=128)
def preview(bench, task):
    from PIL import Image

    from nomoswam.data.samples import compose, decode

    ep = examples(bench)[task]
    rgb = [decode(ep, c, 0, 1)[0] for c in BENCH[bench]["cameras"]]
    buf = BytesIO()
    Image.fromarray(compose(rgb, bench)).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def create_app(schedule=True):
    @asynccontextmanager
    async def lifecycle(app):
        stop = threading.Event()
        if schedule:
            thread = threading.Thread(target=dispatch.web_dispatch, args=(stop,), daemon=True)
            thread.start()
        yield
        if schedule:
            stop.set()
            await asyncio.to_thread(thread.join, 30)

    api = FastAPI(title="NomosWAM", lifespan=lifecycle, docs_url="/api/docs")

    @api.middleware("http")
    async def local(request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin.split("://")[-1] != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-origin control disabled"}, 403)
            if not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"detail": "Use JSON"}, 415)
        return await call_next(request)

    @api.exception_handler(KeyError)
    async def not_found(_, e):
        return JSONResponse({"detail": str(e)}, 404)

    @api.exception_handler(ValueError)
    async def bad(_, e):
        return JSONResponse({"detail": str(e)}, 422)

    @api.get("/api/catalog")
    def catalog():
        return {
            "benchmarks": benchmarks(),
            "gpu_count": len(dispatch.devices()),
            "dev_trials": EVAL["dev_trials"],
        }

    api.get("/api/models")(models)
    api.get("/api/benchmarks")(benchmarks)
    api.get("/api/state")(snapshot)

    @api.get("/api/evaluations")
    def list_jobs(limit: int = Query(200, ge=1, le=1000)):
        return store.jobs(limit)

    api.get("/api/experiments")(reports.runs)
    api.get("/api/ablations/libero")(reports.libero_ablation)

    @api.get("/api/events")
    async def events(request: Request):
        async def stream():
            last = None
            tick = 0
            while not await request.is_disconnected():
                payload = json.dumps(await run_in_threadpool(snapshot), separators=(",", ":"))
                if payload != last:
                    yield f"data: {payload}\n\n"
                    last = payload
                elif tick % 12 == 0:
                    yield ": keepalive\n\n"
                tick += 1
                await asyncio.sleep(1)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/api/experiments/{name}/metrics")
    def metrics(name: str):
        return reports.metrics(name)

    @api.get("/api/experiments/{name}/efficiency")
    def efficiency(name: str):
        points = reports.curve(name)
        return {"points": points, "targets": reports.milestones(points)}

    @api.get("/api/probes")
    def probes():
        return reports.probe_report()

    @api.get("/api/probes/{pid}")
    def probe(pid: str):
        return reports.probe_detail(pid)

    @api.get("/api/probes/{pid}/clips/{index}")
    def probe_video(pid: str, index: int):
        return FileResponse(reports.clip_path(pid, index), media_type="video/mp4")

    @api.get("/api/preview/{bench}")
    def image(bench: Literal["libero", "robotwin"], task: str):
        if task not in tasks(bench):
            raise KeyError(task)
        try:
            return Response(preview(bench, task), media_type="image/jpeg")
        except FileNotFoundError:
            raise HTTPException(404, "Run nomos prepare")

    @api.post("/api/evaluations", status_code=202)
    def enqueue(data: Evaluation):
        job = store.submit(**data.model_dump())
        dispatch.signal_training()
        return job

    @api.get("/api/evaluations/{jid}")
    def detail(jid: str):
        return store.job(jid)

    @api.get("/api/evaluations/{jid}/episodes")
    def rows(
        jid: str,
        success: bool | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
    ):
        store.job(jid)
        return store.episode_page(jid, success, offset, limit)

    @api.post("/api/evaluations/{jid}/{action}")
    def modify(jid: str, action: Literal["cancel", "retry"]):
        job = store.transition(jid, action)
        if action == "retry":
            dispatch.signal_training()
        return job

    @api.get("/api/comparisons/{jid}")
    def comparison(jid: str):
        return reports.summary(jid)

    @api.get("/api/episodes/{eid}/pair")
    def pair(eid: str):
        return store.pair(eid)

    @api.get("/api/episodes/{eid}/trace")
    def trace(eid: str):
        return FileResponse(store.ep_dir(eid) / "trace.json", media_type="application/json")

    @api.get("/api/episodes/{eid}/stream")
    def video(eid: str):
        return FileResponse(store.ep_dir(eid) / "video.mp4", media_type="video/mp4")

    @api.get("/api/live/{jid}/{arm}")
    def live(jid: str, arm: Literal["A", "B"], rank: int = Query(0, ge=0, lt=64)):
        f = store.ep_dir(jid, True) / f"{rank}-{arm}.jpg"

        async def frames():
            last = None
            tick = 0
            while True:
                if tick % 10 == 0 and store.job(jid)["state"] != "running":
                    break
                if f.exists() and (stamp := f.stat().st_mtime_ns) != last:
                    last = stamp
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f.read_bytes() + b"\r\n"
                tick += 1
                await asyncio.sleep(0.125)

        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    dist = ROOT / "web/dist"
    if dist.is_dir():
        api.mount("/", StaticFiles(directory=dist, html=True))
    return api


app = create_app()
