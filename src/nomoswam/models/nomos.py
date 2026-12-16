"""FastWAM with separate policy, action-conditioned rollout and prior calls."""

import copy
import os
from pathlib import Path

import torch
from fastwam.models.wan22.fastwam import FastWAM
from torch import nn

from nomoswam.config import BACKBONE, BENCH, EVAL, MODEL, VARIANTS, WAN_ID, fastwam_env
from nomoswam.data.goals import spatial
from nomoswam.data.samples import context
from nomoswam.models.bridge import Adapter, adapt, policy_field, prior_mode, video_flow
from nomoswam.models.dynamics import ForwardModel
from nomoswam.models.intent import IntentProjection, head_metrics
from nomoswam.models.prepare import model_args
from nomoswam.objectives import flow


def create(bench, variant, device, *, inference=False):
    fastwam_env()
    cfg = model_args(bench)
    core = FastWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=torch.bfloat16,
        model_id=WAN_ID,
        tokenizer_model_id=WAN_ID,
        redirect_common_files=False,
        load_text_encoder=False,
        video_dit_config=cfg["video_dit_config"],
        action_dit_config=cfg["action_dit_config"],
        action_dit_pretrained_path=None if inference else str(BACKBONE),
        proprio_dim=BENCH[bench]["state_dim"],
        action_train_shift=1.0,
        action_infer_shift=1.0,
    )
    return Nomos(core, variant, context(bench, ""))


class Nomos(nn.Module):
    def __init__(self, core, variant, empty):
        super().__init__()
        self.core = core
        self.options = VARIANTS[variant]
        self.cfg = dict(MODEL)
        self.kind = self.options["bridge"]
        self.domain = self.options["prior"] == "domain"
        if not self.options.get("full_video"):
            adapt(core.video_expert, self.cfg["lora_rank"], self.domain)
        self.adapters = [layer for layer in core.video_expert.modules() if isinstance(layer, Adapter)]
        if self.kind == "cross":
            self.project = nn.Linear(core.action_expert.action_dim, core.video_expert.hidden_dim).to(
                device=core.device, dtype=core.torch_dtype
            )
        else:
            self.project = None
        self.register_buffer("empty", empty.to(core.device, core.torch_dtype), persistent=False)
        self.register_buffer("calibration", torch.zeros((), device=core.device))
        self.intent = None
        if variant == "E1":
            channels = core.video_expert.in_dim
            bench = "libero" if core.action_expert.action_dim == 7 else "robotwin"
            self.intent = IntentProjection(channels, core.text_dim, len(empty)).to(
                core.device, core.torch_dtype
            )
            self.dynamics = ForwardModel(
                channels, core.proprio_dim, core.action_expert.action_dim, EVAL[bench]["replan"]
            ).to(core.device, core.torch_dtype)
        self.frozen_action = None
        self.set_stage(1)

    def set_stage(self, stage):
        self.stage = stage
        self.requires_grad_(False)
        self.core.eval()
        self.core.action_expert.requires_grad_(True)
        if stage == 1:
            if self.intent is not None:
                self.intent.requires_grad_(True)
                self.dynamics.requires_grad_(True)
            self.core.proprio_encoder.requires_grad_(True)
            if self.options.get("full_video"):
                self.core.video_expert.requires_grad_(True)
            for adapter in self.adapters:
                adapter.delta.requires_grad_(True)
                if self.domain:
                    adapter.domain.requires_grad_(True)
            if self.project is not None:
                self.project.requires_grad_(True)
        elif self.kind == "mot" and self.frozen_action is None:
            self.frozen_action = copy.deepcopy(self.core.action_expert).eval().requires_grad_(False)
        self.core.action_expert.train()

    @property
    def distilled(self):
        return self.stage == 2 and self.options["objective"] != "supervised"

    @property
    def semantic(self):
        return self.options["objective"] == "semantic"

    def export(self):
        # A delta checkpoint deliberately omits Wan, VAE and optimizer state.
        return {
            k: p.detach().cpu()
            for k, p in self.named_parameters()
            if k.startswith(
                ("core.action_expert.", "core.proprio_encoder.", "project.", "intent.", "dynamics.")
            )
            or (
                k.startswith("core.video_expert.")
                and (self.options.get("full_video") or ".delta." in k or ".domain." in k)
            )
        }

    def restore(self, state):
        expected = {
            k
            for k, p in self.named_parameters()
            if k.startswith(
                ("core.action_expert.", "core.proprio_encoder.", "project.", "intent.", "dynamics.")
            )
            or (
                k.startswith("core.video_expert.")
                and (self.options.get("full_video") or ".delta." in k or ".domain." in k)
            )
        }
        if set(state) != expected:
            raise ValueError(f"Incompatible policy keys: {sorted(expected ^ set(state))[:4]}")
        with torch.no_grad():
            for k, p in self.named_parameters():
                if k in state:
                    if p.shape != state[k].shape:
                        raise ValueError(f"Weight shape mismatch: {k}")
                    p.copy_(state[k])

    def move(self, x):
        return x.to(self.core.device, self.core.torch_dtype, non_blocking=True)

    @torch.no_grad()
    def latent(self, row):
        if "sources" in row:
            sources = row["sources"]
            missing = [i for i, (_, z, _) in enumerate(sources) if z is None]
            values = [z for _, z, _ in sources]
            if missing:
                zs = self.latent({"video": torch.stack([sources[i][2] for i in missing])})
                for i, v in zip(missing, zs):
                    path = Path(sources[i][0])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    values[i] = v.cpu().clone()
                    torch.save(values[i], tmp)
                    tmp.replace(path)
            return self.move(torch.stack(values))
        if "latent" in row:
            return self.move(row["latent"])
        return self.core.vae.model.encode(self.move(row["video"]), self.core.vae.scale)

    def field(self, z, row, condition=None):
        c = self.move(row["context"]) if condition is None else condition
        mask = torch.ones(c.shape[:2], dtype=torch.bool, device=c.device)
        ctx, mask = self.core._append_proprio_to_context(c, mask, self.move(row["proprio"]))
        return policy_field(self.core, z[:, :, :1], ctx, mask, self.cfg["checkpoint_blocks"]), ctx

    def bridge(self, z, t, ctx, action, keep=None):
        mot = None
        if self.kind == "mot":
            mot = self.frozen_action if self.stage == 2 else self.core.action_expert
        return video_flow(
            self.core,
            z,
            t,
            ctx,
            actions=action,
            project=self.project,
            keep=keep,
            mot_action=mot,
            keep_blocks=self.cfg.get("keep_video_blocks", 0),
            recompute=self.cfg["checkpoint_blocks"],
        )

    @torch.no_grad()
    def prior(self, z, t, ctx):
        with prior_mode(self.adapters, self.options["prior"]):
            return video_flow(self.core, z, t, ctx)

    def semantic_score(self, first, future, c, tau, eps):
        """Frozen teacher, differentiable in the candidate, including its FM target."""
        s = flow.expand(tau, future)
        noisy = (1 - s) * future.float() + s * eps.float()
        z = torch.cat([first, noisy.to(first)], 2)
        t = (tau * self.core.train_video_scheduler.num_train_timesteps).to(first)

        def field(text):
            with prior_mode(self.adapters, "base"):
                return video_flow(self.core, z, t, text, recompute=self.cfg["checkpoint_blocks"])

        pos = field(c)
        neg = field(self.empty.expand(len(c), -1, -1))
        return flow.semantic_score(pos, neg, eps.float() - future.float())

    def semantic_gradient(self, first, future, c, margin=None, noise=None):
        """Take the VJP here, before leaving base mode, including block recomputation."""
        x = future.detach().requires_grad_(True)
        if noise is None:
            tau = torch.empty(len(c), device=c.device).uniform_(*self.cfg["tau"])
            eps = torch.randn_like(x)
        else:
            tau, eps = noise
        with prior_mode(self.adapters, "base"):
            score = self.semantic_score(first.detach(), x, c, tau, eps)
            losses = flow.semantic_loss(score, margin)
            (g,) = torch.autograd.grad(losses.mean(), x)
        return g.detach(), score.detach(), losses.detach()

    @torch.no_grad()
    def targets(self, row):
        if "goal_features" in row:
            return self.move(row["goal_features"])
        rgb = row["goal_pixels"]
        frames = rgb.flatten(0, 1).unsqueeze(2)
        z = self.latent({"video": frames})
        return spatial(z[:, :, 0]).to(z.dtype).unflatten(0, (len(rgb), 3))

    def supervised(self, row):
        z = self.latent(row)
        action = self.move(row["action"])
        cond = None
        if self.intent is not None:
            now = spatial(z[:, :, 0]).to(z.dtype)
            goals = self.targets(row)
            routes = row["route"].to(z.device, non_blocking=True)
            cond = self.intent(now, goals[:, 2], self.move(row["context"]), routes)
        fn, ctx = self.field(z, row, cond)
        sched = self.core.train_action_scheduler
        noisy, t, target = flow.corrupt(action, sched)
        if self.intent is not None:
            features = []

            def observe(_, inputs, output):
                features.append(inputs[0].detach())

            with self.core.action_expert.head.register_forward_hook(observe):
                pred = fn(noisy, t)
        else:
            pred = fn(noisy, t)
        loss = flow.flow_loss(pred, target, sched, t)
        metrics = {"action_fm": loss.detach()}
        if self.intent is not None:
            metrics.update(head_metrics(features[0], pred, target, sched.training_weight(t), routes))
            metrics["fallback_count"] = row["fallback"].to(z.device).sum()
            metrics["goal_offset"] = row["goal_offset"].to(z.device).float().mean()
            if self.stage == 1:
                dynamics, parts = self.dynamics.loss(
                    now,
                    self.move(row["proprio"]),
                    action,
                    goals[:, :2],
                    self.move(row["future_proprio"]),
                    self.options["proprio_weight"],
                )
                metrics.update(parts, forward_loss=dynamics.detach())
                loss = loss + self.options["forward_weight"] * dynamics
        if self.stage == 2:
            return loss, metrics, pred
        schedule = self.core.train_video_scheduler
        noisy, t, target = flow.corrupt(z[:, :, 1:], schedule)
        xt = torch.cat([z[:, :, :1], noisy], 2)
        text = self.move(row["context"])
        if self.kind == "none":
            v = self.bridge(xt, t, ctx, None)
        else:
            drop = torch.rand(len(z), 1, 1, device=z.device) < self.cfg["text_dropout"]
            keep = torch.rand(len(z), device=z.device) >= self.cfg["action_dropout"]
            v = self.bridge(xt, t, torch.where(drop, self.empty, text), action, keep)
        video = flow.flow_loss(v, target, schedule, t)
        metrics["video_fm"] = video.detach()
        loss = loss + video
        if self.domain:
            # Independent text-only adapter. No proprioception or action conditioning.
            # Do not checkpoint this call, which would replay in policy mode.
            with prior_mode(self.adapters, "domain"):
                p = video_flow(self.core, xt, t, torch.where(drop, self.empty, text))
            domain = flow.flow_loss(p, target, schedule, t)
            metrics["domain_fm"] = domain.detach()
            loss = loss + domain
        return loss, metrics, pred

    def rollout(self, row):
        first = self.latent(row)
        if first.shape[2] != 1 or "action" in row:
            raise ValueError("Unlabelled rollout must use only the current observation.")
        fn, _ = self.field(first, row)
        init = first.new_empty(len(first), 32, self.core.action_expert.action_dim).normal_()
        keep = self.cfg["backprop_steps"]
        proposal = flow.integrate(
            init, self.core.infer_action_scheduler, self.cfg["action_steps"], keep, fn
        )
        future = self.imagine(first, proposal, keep)
        return first, proposal, future

    def imagine(self, first, action, keep=0, noise=None):
        if noise is None:
            noise = torch.randn_like(first.expand(-1, -1, 2, -1, -1))

        def bridge_step(future, t):
            return self.bridge(
                torch.cat([first, future], 2), t, self.empty.expand(len(first), -1, -1), action
            )

        return flow.integrate(
            noise, self.core.infer_video_scheduler, self.cfg["bridge_steps"], keep, bridge_step
        )

    @torch.no_grad()
    def supervise_future(self, first, proposal, future, c, wrong):
        mode = self.options["objective"]
        null = self.empty.expand(len(c), -1, -1)
        if mode == "mismatch":
            c = wrong
        elif mode == "empty":
            c = null
        tau = torch.empty(len(c), device=c.device).uniform_(*self.cfg["tau"])
        t = (tau * self.core.train_video_scheduler.num_train_timesteps).to(c.dtype)
        eps = torch.randn_like(future)
        s = flow.expand(tau, future)
        noisy = (1 - s) * future.float() + s * eps.float()
        z = torch.cat([first, noisy.to(first)], 2)
        pos, neg = self.prior(z, t, c), self.prior(z, t, null)
        if mode == "double_cfg":
            cond = self.bridge(z, t, null, proposal)
            uncond = self.bridge(
                z, t, null, proposal, torch.zeros(len(c), dtype=torch.bool, device=c.device)
            )
            return flow.double_cfg(pos, neg, cond, uncond)
        return flow.sds(noisy, eps, flow.guided(pos, neg, self.cfg["cfg_scale"]), tau)

    def forward(self, batch, step=0, feedback=True):
        if not self.distilled or not feedback:
            anchor, metrics, _ = self.supervised(batch["label"])
            return anchor, metrics
        # Direct contribution of the last Euler step to the shared output matrix.
        # Capturing head inputs avoids a second ZeRO gradient reduction.
        features = []

        def observe(_, inputs, output):
            features.append(inputs[0].detach())

        row = batch["unlabel"]
        with self.core.action_expert.head.register_forward_hook(observe):
            anchor, metrics, pred = self.supervised(batch["label"])
            first, proposal, future = self.rollout(row)
        if self.semantic:
            margin = None if self.options.get("no_margin") else row["margin"].to(first.device)
            g, score, losses = self.semantic_gradient(first, future, self.move(row["context"]), margin)
            active = (score < margin) if margin is not None else torch.ones_like(score, dtype=torch.bool)
            metrics.update(
                semantic_score=score.mean(),
                semantic_loss=losses.mean(),
                semantic_active=active.float().mean(),
            )
            match = (future.float() * g.float()).sum()
        else:
            g = self.supervise_future(
                first, proposal, future, self.move(row["context"]), self.move(batch["wrong"])
            )
            match = flow.match_gradient(future, g)
        # Explicit VJP through the frozen bridge. One backward through the policy,
        # no teacher graph, no gradients of the calibration coefficients.
        (ga,) = torch.autograd.grad(match, proposal)
        (ref,) = torch.autograd.grad(anchor, pred, retain_graph=True)
        norm, base, _ = flow.gradient_stats(ga, ref)
        with torch.no_grad():

            def weight_grad(g, x):
                return g.float().flatten(0, 1).T @ x.float().flatten(0, 1)

            # Euler runs from t=1 to 0. The last delta is negative.
            left = weight_grad(-ga, features[-1])
            right = weight_grad(ref, features[0])
            metrics["head_cosine"] = torch.nn.functional.cosine_similarity(
                left.flatten(), right.flatten(), dim=0
            )
        # A satisfied hinge contributes exactly zero. All ranks must agree on when
        # to initialize calibration, even if only one rank has an active example.
        invalid = ~torch.isfinite(norm) | ~torch.isfinite(base)
        if self.semantic:
            invalid = invalid | ~torch.isfinite(score).all() | ((norm == 0) & active.any())
        else:
            invalid = invalid | (norm == 0)
        if invalid:
            raise FloatingPointError("Missing or invalid action gradient through bridge")
        if self.calibration.item() == 0:
            ratio = torch.stack(
                [torch.where(norm > 0, base / norm.clamp_min(1e-20), 0.0), (norm > 0).float()]
            )
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(ratio)
            self.calibration.copy_((ratio[0] / ratio[1].clamp_min(1)).detach())
        scale = (
            self.calibration
            * self.cfg["gradient_ratio"]
            * min(1.0, (step + 1) / self.cfg["gradient_warmup"])
        )
        surrogate = (proposal.float() * ga.detach().float()).sum()
        metrics.update(
            bridge_grad=norm.detach(),
            anchor_grad=base.detach(),
            sds_scale=scale.detach(),
            sds_surrogate=surrogate.detach(),
            static_rate=(proposal.detach().float().diff(dim=1).abs().mean((1, 2)) < 1e-3).float().mean(),
            outlier_rate=(proposal.detach().abs() > 5).float().mean(),
        )
        return anchor + scale * surrogate, metrics


def diagnostic_model(meta, folder, device="cuda:0"):
    """Restore unmerged video adapters and the correct frozen M3 bridge."""
    net = create(meta["benchmark"], meta["variant"], device, inference=True)

    def restore(path):
        net.restore(torch.load(path / "policy.pt", map_location="cpu", weights_only=True, mmap=True))

    if meta["variant"] == "M3" and meta["stage"] == 2:
        switch = meta["global_step"] - meta["step"] if "global_step" in meta else meta["totals"][0]
        restore(folder.parent / f"s1-{switch:07d}")
        net.set_stage(2)
    restore(folder)
    net.set_stage(meta["stage"])
    return net.eval()
