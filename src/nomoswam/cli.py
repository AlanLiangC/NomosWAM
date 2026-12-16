"""Command-line interface. The coordinator and web process never initialize CUDA."""

import argparse
import json
import os
import tempfile

from nomoswam.config import BACKBONE, BENCH, DATA, ROOT, RUNS, RUNTIME, TRAIN, VARIANTS, WAN, atomic
from nomoswam.data.manifest import audit, manifest_file, prepare
from nomoswam.evaluation.client import missing
from nomoswam.orchestration import dispatch, reports, store
from nomoswam.storage import configure_storage
from nomoswam.training.supervisor import experiments, train


def doctor():
    weights = list(WAN.glob("diffusion_pytorch_model*.safetensors"))
    return {
        "visible_gpus": dispatch.devices(),
        "storage": {
            "temp": tempfile.gettempdir(),
            "cache": os.getenv("XDG_CACHE_HOME"),
            "runtime": str(RUNTIME),
            "runs": str(RUNS),
        },
        "dataset": str(DATA),
        "weights": str(WAN),
        "shards": len(weights),
        "vae": (WAN / "Wan2.2_VAE.pth").is_file(),
        "t5": (WAN / "models_t5_umt5-xxl-enc-bf16.pth").is_file(),
        "backbone": BACKBONE.exists(),
        "web": (ROOT / "web/dist/index.html").exists(),
        "benchmarks": {
            b: {
                "simulator_missing": missing(b),
                "manifests": {p: manifest_file(b, p).exists() for p in TRAIN["budgets"]},
            }
            for b in BENCH
        },
        "checkpoints": list(store.models()),
    }


def main():
    configure_storage(ROOT)
    parser = argparse.ArgumentParser(prog="nomos")
    modes = parser.add_subparsers(dest="command", required=True)
    modes.add_parser("doctor").add_argument(
        "--deep",
        action="store_true",
        help="Check nested splits, every episode file and required text caches",
    )
    a = modes.add_parser("prepare")
    a.add_argument("--benchmark", choices=["all", *BENCH], default="all")
    a.add_argument("--data-only", action="store_true")
    a.add_argument("--device", default="cuda")
    t = modes.add_parser("train")
    t.add_argument("--experiment", required=True, choices=experiments())
    t.add_argument("--variant", choices=VARIANTS)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--gpus", type=int, default=8)
    t.add_argument("--batch", type=int, default=TRAIN["batch"])
    t.add_argument("--micro", type=int, default=1)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--cache", action="store_true")
    t.add_argument("--schedule", choices=["early", "legacy", "intent"])
    t.add_argument("--feedback-every", type=int, choices=[1, 4, 8])
    t.add_argument(
        "--until-step",
        type=int,
        help="Validate and save a resumable checkpoint at this global step, without changing the LR schedule",
    )
    t.add_argument("--no-zero", action="store_true")
    t.add_argument(
        "--smoke", action="store_true", help="One supervised optimizer update and a checkpoint"
    )
    e = modes.add_parser("eval")
    e.add_argument("--checkpoint", nargs="+", required=True)
    e.add_argument("--preset", choices=["custom", "dev", "full"], default="custom")
    e.add_argument("--suite", nargs="+")
    e.add_argument("--task", nargs="+")
    e.add_argument("--trials", type=int, default=1)
    e.add_argument("--instruction", choices=["seen", "unseen"], default="unseen")
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--queue-only", action="store_true")
    modes.add_parser("validate").add_argument("--checkpoint", required=True)
    probe_cmd = modes.add_parser("probe")
    probe_cmd.add_argument("--checkpoint", required=True)
    probe_cmd.add_argument("--suite", required=True)
    probe_cmd.add_argument("--task", required=True)
    probe_cmd.add_argument("--seed", type=int, default=42)
    probe_cmd.add_argument(
        "--mode", choices=["response", "semantic", "gradient", "equivalence"], default="response"
    )
    probe_cmd.add_argument("--prefix", type=int, default=0, help="Policy steps before the gradient test")
    r = modes.add_parser("report")
    target = r.add_mutually_exclusive_group(required=True)
    target.add_argument("--experiment")
    target.add_argument("--job")
    r.add_argument("--output")
    c = modes.add_parser("compare")
    c.add_argument("--experiment", required=True, choices=experiments())
    c.add_argument("--seeds", type=int, nargs="+", default=TRAIN["seeds"])
    c.add_argument("--baseline", choices=VARIANTS, default="B2")
    c.add_argument("--candidate", choices=VARIANTS)
    c.add_argument("--output")
    c.add_argument("--metric", choices=["success", "efficiency"], default="success")
    c.add_argument("--schedule", choices=["early", "legacy", "intent"])
    c.add_argument("--feedback-every", type=int, choices=[1, 4, 8], help="Candidate feedback period")
    s = modes.add_parser("serve")
    s.add_argument("--port", type=int, default=8772)
    args = parser.parse_args()
    if args.command in ("train", "compare"):
        field = "variant" if args.command == "train" else "candidate"
        if getattr(args, field) is None:
            setattr(args, field, "M6" if args.experiment.endswith("_100pct") else "M1")
        if getattr(args, field) == "E1" and args.schedule is None:
            args.schedule = "intent"
    if args.command == "prepare":
        for b in BENCH if args.benchmark == "all" else [args.benchmark]:
            prepare(b)
        if not args.data_only:
            from nomoswam.models.prepare import prepare_weights

            with store.lease():
                prepare_weights(args.device)
        return
    if args.command == "train":
        return train(args)
    if args.command == "serve":
        import uvicorn

        return uvicorn.run(
            "nomoswam.server.app:app",
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            timeout_graceful_shutdown=10,
        )
    if args.command == "eval":
        j = store.submit(
            args.checkpoint, args.preset, args.suite, args.task, args.trials, args.seed, args.instruction
        )
        print(j["id"], flush=True)
        dispatch.signal_training()
        if args.queue_only:
            return
        out = dispatch.wait(j["id"])
    elif args.command == "validate":
        from nomoswam.training.validate import validate_checkpoint

        out = validate_checkpoint(args.checkpoint)
    elif args.command == "probe":
        from nomoswam.evaluation.probe import probe

        out = probe(args.checkpoint, args.suite, args.task, args.seed, args.mode, args.prefix)
    elif args.command == "compare":
        method = reports.efficiency if args.metric == "efficiency" else reports.paired_experiment
        out = method(
            args.experiment,
            args.baseline,
            args.candidate,
            args.seeds,
            args.schedule,
            args.feedback_every,
        )
        if args.output:
            atomic(args.output, out)
    elif args.command == "report":
        out = reports.summary(args.job) if args.job else reports.report(args.experiment)
        if args.output:
            atomic(args.output, out)
    else:
        out = doctor()
        if args.deep:
            out["audit"] = {b: audit(b) for b in BENCH}
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
