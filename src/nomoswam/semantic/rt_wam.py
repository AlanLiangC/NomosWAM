"""RoboTwin Semantic Alignment with the released three-camera FastWAM policy."""

import hashlib
import time

import numpy as np
import torch
from torch import nn

from nomoswam.config import MODEL_ROOT, WAN, WAN_ID, fastwam_env, read
from nomoswam.data.samples import compose

REVISION = "8eaceeb24c3cc92ff2a9c9a9d266a4941b836705"
WEIGHTS = MODEL_ROOT / "yuanty" / "fastwam" / REVISION / "robotwin_uncond_3cam_384.pt"
STATS = WEIGHTS.with_name(WEIGHTS.stem + "_dataset_stats.json")
VAE = WAN / "Wan2.2_VAE.pth"
SHA = {
    WEIGHTS: "776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63",
    STATS: "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095",
    VAE: "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",
}
REFERENCE = "fastwam-robotwin-384-release"
LENGTH, REPLAN = 32, 24
DTYPE = torch.bfloat16


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(2**20):
            h.update(chunk)
    return h.hexdigest()


def verify_files():
    for file, sha in SHA.items():
        if file_sha256(file) != sha:
            raise ValueError(f"Unexpected source weights or statistics: {file}")


class Codec:
    mode = "absolute"
    spacing = 1

    def __init__(self):
        stats = read(STATS)
        for key in ("action", "state"):
            info = stats[key]["default"]
            mean, std = (np.array(info["global_" + k], np.float32) for k in ("mean", "std"))
            if mean.shape != (14,) or std.shape != (14,) or not (std > 0).all():
                raise ValueError("Incorrect normalization for the two arms")
            setattr(self, key, (1 / (std + 1e-8), -mean / (std + 1e-8)))

    def normalize(self, x, field="state"):
        scale, offset = getattr(self, field)
        return np.clip(np.asarray(x, np.float32) * scale + offset, -5, 5)

    def decode(self, x):
        scale, offset = self.action
        return (x - offset) / scale


def backbone(device):
    from fastwam.models.wan22.fastwam import FastWAM
    from transformers.modeling_utils import no_init_weights

    from nomoswam.models.prepare import model_args

    fastwam_env()
    cfg = model_args("robotwin")
    start = time.monotonic()
    with no_init_weights():
        net = FastWAM.from_wan22_pretrained(
            device=str(device),
            torch_dtype=DTYPE,
            model_id=WAN_ID,
            tokenizer_model_id=WAN_ID,
            redirect_common_files=False,
            load_text_encoder=False,
            skip_dit_load_from_pretrain=True,
            proprio_dim=14,
            action_train_shift=1.0,
            action_infer_shift=1.0,
            video_dit_config=cfg["video_dit_config"],
            action_dit_config=cfg["action_dit_config"],
        )
    state = torch.load(WEIGHTS, weights_only=True, map_location="cpu", mmap=True)
    if state["step"] != 29355 or state["torch_dtype"] != "torch.bfloat16":
        raise ValueError("Wrong FastWAM release")
    net.mot.load_state_dict(state["mot"], strict=True)
    net.proprio_encoder.load_state_dict(state["proprio_encoder"], strict=True)
    print("Loaded RoboTwin FastWAM in", round(time.monotonic() - start, 1), "s", flush=True)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def prefill(net, latent, q, text):
    """Exactly the release's first-frame causal path, batched, with padding visible."""
    mask = torch.ones(text.shape[:2], dtype=torch.bool, device=text.device)
    ctx, mask = net._append_proprio_to_context(text, mask, q)
    tokens, _, mod, visual_ctx, cm, freqs, _, _, _, per = net.video_expert.prepare(
        x=latent,
        timestep=latent.new_zeros(len(q)),
        context=ctx,
        context_mask=mask,
        action=None,
        fuse_vae_embedding_in_latents=True,
    )
    n = tokens.shape[1]
    attn = net._build_mot_attention_mask(
        video_seq_len=n, action_seq_len=LENGTH, video_tokens_per_frame=per, device=tokens.device
    )
    k, v = net.mot.prefill_video_cache_tensor(tokens, freqs, mod, visual_ctx, cm, attn[:n, :n])
    return ctx, mask, k, v, attn[n:, :]


def velocity(net, cache, x, t):
    return net._denoise_action_with_video_cache(x, t, *cache)


class LowRank(nn.Module):
    """Use fp32 master weights, BF16 matmuls. Start exactly at the release."""

    def __init__(self, linear, rank):
        super().__init__()
        self.base = linear
        self.delta = nn.Sequential(
            nn.Linear(linear.in_features, rank, bias=False),
            nn.Linear(rank, linear.out_features, bias=False),
        ).to(linear.weight.device)
        nn.init.zeros_(self.delta[1].weight)

    def forward(self, x):
        a, b = self.delta
        h = nn.functional.linear(x, a.weight.to(x.dtype))
        return self.base(x) + nn.functional.linear(h, b.weight.to(x.dtype))


def adapt(net, cfg):
    blocks = net.action_expert.blocks
    n = cfg["layers"]
    if not 1 <= n <= len(blocks) or cfg["rank"] < 1:
        raise ValueError("Invalid action adapter")
    params = nn.ModuleDict()
    for i in range(len(blocks) - n, len(blocks)):
        for attention in ("self_attn", "cross_attn"):
            attn = getattr(blocks[i], attention)
            for name in ("q", "v"):
                proj = LowRank(getattr(attn, name), cfg["rank"])
                setattr(attn, name, proj)
                params[f"layer{i}_{attention}_{name}"] = proj.delta
    return params


class Deployment:
    """Only action adapters and the shared frozen policy are needed during control."""

    def __init__(self, device, meta=None, folder=None):
        self.codec, self.device = Codec(), torch.device(device)
        self.net = backbone(device)
        if meta is not None:
            cfg = meta["wam_policy"]
            if cfg["release"] != SHA[WEIGHTS]:
                raise ValueError("Mismatched policy base")
            adapter = adapt(self.net, cfg)
            adapter.load_state_dict(
                torch.load(folder / "policy.pt", weights_only=True, map_location="cpu")
            )
            self.net.eval().requires_grad_(False)
        self.ts, self.dt = self.net.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=10, device=self.device, dtype=DTYPE
        )
        self.graph = None

    def denoise(self, latent, q, ctx, x):
        # Each denoise iteration has the same shape and reads the same K/V cache.
        if self.graph is None:
            self.inputs = [z.clone() for z in (latent, q, ctx)]
            self.x, self.t = x.clone(), self.ts[:1].clone()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    cache = prefill(self.net, *self.inputs)
                    velocity(self.net, cache, self.x, self.t)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.cache = prefill(self.net, *self.inputs)
                self.action_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.action_graph, stream=stream):
                    self.pred = velocity(self.net, self.cache, self.x, self.t)
            torch.cuda.current_stream().wait_stream(stream)
        for buf, arg in zip(self.inputs, (latent, q, ctx)):
            buf.copy_(arg)
        self.graph.replay()
        for i in range(len(self.ts)):
            self.x.copy_(x)
            self.t.copy_(self.ts[i : i + 1])
            self.action_graph.replay()
            x = x + self.pred * self.dt[i]
        return x

    @torch.inference_mode()
    def __call__(self, images, state, ctx, seed, *, history=None):
        rgb = torch.from_numpy(compose(images, "robotwin")).permute(2, 0, 1)[None]
        rgb = rgb.to(self.device, DTYPE) * (2 / 255) - 1
        latent = self.net._encode_input_image_latents_tensor(rgb)
        q = torch.as_tensor(self.codec.normalize(state), device=self.device, dtype=DTYPE)[None]
        text = ctx[None].to(self.device, DTYPE)
        noise = torch.randn(1, LENGTH, 14, generator=torch.Generator().manual_seed(seed))
        pred = self.denoise(latent, q, text, noise.to(self.device, DTYPE))
        commands = self.codec.decode(pred[0].float().cpu().numpy())
        if commands.shape != (LENGTH, 14) or not np.isfinite(commands).all():
            raise FloatingPointError("Invalid action forecast")
        return commands
