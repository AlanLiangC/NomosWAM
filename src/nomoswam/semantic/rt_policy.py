"""Execute the same 10-point policy as trained, using the native RoboTwin qpos interface."""

import numpy as np
import torch

from .frames import HORIZON
from .rt_frames import pack


@torch.inference_mode()
def predict(net, codec, images, state, text, seed, device, history=None):
    rgb = torch.as_tensor(pack(images), device=device)[None]
    q = torch.as_tensor(codec.state(state), device=device)[None]
    noise = torch.randn(
        (1, HORIZON, 14), generator=torch.Generator(device).manual_seed(seed), device=device
    )
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False
    ):
        d = None
        if net.motion is not None:
            if history is None or not len(history):
                raise ValueError("A motion policy requires a trajectory-local history")
            before = np.asarray([history[max(0, len(history) - 1 - k)] for k in (5, 10)], np.float32)
            d = q[:, None] - torch.as_tensor(codec.state(before), device=device)[None]
        a = net(rgb, q, text.to(device)[None], noise, deltas=d)[0]
    command = codec.commands(state, a.float().cpu().numpy())
    if command.shape != (HORIZON * codec.spacing, 14) or not np.isfinite(command).all():
        raise ValueError("Bad RoboTwin output")
    return command


def overlapping(current, previous):
    """Two consecutive 20-tick forecasts with a 10-tick overlap, in physical units."""
    if current.shape != (20, 14) or (previous is not None and previous.shape != current.shape):
        raise ValueError("Expected 20-tick dual-arm forecasts")
    if previous is None:
        return current[:10]
    # At a new observation keep the velocity implied by the preceding plan.
    # Hand over to the newer forecast smoothly within that control block.
    w = np.linspace(0.15, 1, 10, dtype=np.float32)[:, None]
    return (1 - w) * previous[10:] + w * current[:10]
