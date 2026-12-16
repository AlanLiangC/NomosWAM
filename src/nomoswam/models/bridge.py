"""Training-only adapters around the unmodified, pinned FastWAM modules."""

from contextlib import contextmanager

import torch
from fastwam.models.wan22.wan_video_dit import create_group_causal_attn_mask, sinusoidal_embedding_1d
from torch import nn
from torch.utils.checkpoint import checkpoint


class Adapter(nn.Module):
    def __init__(self, base, rank, domain=False):
        super().__init__()
        self.base = base
        self.scale = 1.0
        self.use_domain = False

        def pair():
            a = nn.Linear(base.in_features, rank, bias=False)
            b = nn.Linear(rank, base.out_features, bias=False)
            nn.init.zeros_(b.weight)
            return nn.Sequential(a, b).to(base.weight)

        self.delta = pair()
        self.domain = pair() if domain else None

    def forward(self, x):
        result = self.base(x)
        if self.use_domain:
            return result + self.domain(x)
        if self.scale:
            return result + self.delta(x) * self.scale
        return result


def adapt(video, rank, domain):
    for block in video.blocks:
        for attention in (block.self_attn, block.cross_attn):
            for key in ("q", "k", "v", "o"):
                setattr(attention, key, Adapter(getattr(attention, key), rank, domain))


@contextmanager
def prior_mode(adapters, mode):
    # The semantic VJP keeps base mode active over checkpoint recomputation.
    previous = [(layer.scale, layer.use_domain) for layer in adapters]
    for layer in adapters:
        layer.scale, layer.use_domain = (0.5 if mode == "soup" else 0.0), mode == "domain"
    try:
        yield
    finally:
        for layer, settings in zip(adapters, previous):
            layer.scale, layer.use_domain = settings


def merge(video):
    """Fold policy LoRA into the first-frame encoder for deployment."""
    for block in video.blocks:
        for attention in (block.self_attn, block.cross_attn):
            for name in ("q", "k", "v", "o"):
                layer = getattr(attention, name)
                if isinstance(layer, Adapter):
                    down, up = layer.delta
                    with torch.no_grad():
                        layer.base.weight.add_(
                            (up.weight.float() @ down.weight.float()).to(layer.base.weight)
                        )
                    setattr(attention, name, layer.base)


def positions(length, width, device, dtype):
    # Vendor's helper returns the dtype of its input. Integer arange discards
    # all fractional sine and cosine values.
    index = torch.arange(length, device=device, dtype=torch.float32)
    return sinusoidal_embedding_1d(width, index).to(dtype)


def conditioned_context(ctx, mask, actions, project, frames, per_frame, keep):
    n, length = actions.shape[:2]
    if frames < 2 or length % (frames - 1):
        raise ValueError("Actions must divide evenly over future latent groups")
    emb = project(actions)
    emb = emb + positions(length, emb.shape[-1], emb.device, emb.dtype)
    allowed = create_group_causal_attn_mask(
        frames - 1, per_frame, length // (frames - 1), mode="group_diagonal"
    ).to(ctx.device)
    m = torch.zeros((n, frames * per_frame, length), dtype=torch.bool, device=ctx.device)
    m[:, per_frame:] = allowed
    if keep is not None:
        m &= keep[:, None, None]
    return torch.cat([ctx, emb], 1), torch.cat([mask, m], 2)


def run_block(block, recompute, *args):
    if recompute and torch.is_grad_enabled():
        return checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False)
    return block(*args)


def video_flow(
    core,
    z,
    t,
    text,
    *,
    actions=None,
    project=None,
    keep=None,
    mot_action=None,
    recompute=False,
    keep_blocks=0,
):
    v = core.video_expert
    valid = torch.ones(text.shape[:2], device=z.device, dtype=torch.bool)
    x, emb, mod, ctx, mask, freqs, f, h, w, per = v.prepare(
        z, t, text, valid, fuse_vae_embedding_in_latents=True
    )
    att = v.build_video_to_video_mask(x.shape[1], per, x.device)
    if actions is not None and mot_action is not None:
        # Re-encode the *clean* chunk in its own pass. Never expose it to the noisy policy stream.
        a, _, am, ac, acm, af = mot_action.prepare(actions, torch.zeros_like(t), text, valid)
        length = x.size(1)
        joint = core._build_mot_attention_mask(length, a.size(1), per, x.device)
        joint[per:length, length:] = True
        if keep is not None:
            joint = joint[None, None].repeat(len(x), 1, 1, 1)
            joint[:, :, per:length, length:] &= keep[:, None, None, None]
        for vb, ab in zip(v.blocks, mot_action.blocks):
            x, a = run_block(
                core.mot._forward_joint_layer,
                recompute,
                vb,
                ab,
                x,
                a,
                freqs,
                af,
                mod,
                am,
                ctx,
                mask,
                ac,
                acm,
                joint,
            )
    else:
        if actions is not None:
            ctx, mask = conditioned_context(ctx, mask, actions, project, f, per, keep)
        for i, block in enumerate(v.blocks):
            x = run_block(block, recompute and i >= keep_blocks, x, ctx, mod, freqs, mask, att)
    return v.post(x, emb, f, h, w)[:, :, 1:]


def policy_field(core, first, ctx, mask, recompute):
    v = core.video_expert
    t = first.new_zeros(len(first))
    x, _, mod, c, m, freqs, _, _, _, per = v.prepare(
        first, t, ctx, mask, fuse_vae_embedding_in_latents=True
    )
    joint = core._build_mot_attention_mask(x.shape[1], 32, per, x.device)
    kv = run_block(
        core.mot.prefill_video_cache_tensor, recompute, x, freqs, mod, c, m, joint[:per, :per]
    )

    def fn(noisy, t):
        return run_block(
            core._denoise_action_with_video_cache, recompute, noisy, t, ctx, mask, *kv, joint[per:, :]
        )

    return fn
