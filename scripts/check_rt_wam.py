"""Check two complete native and CUDA graph forecasts before using the new policy."""

import torch

from nomoswam.config import BENCH, PROMPT, RUNS, atomic
from nomoswam.data.manifest import load_manifest
from nomoswam.data.samples import compose, context, current_state, decode
from nomoswam.orchestration import store
from nomoswam.semantic.rt_wam import DTYPE, LENGTH, REFERENCE, STATS, Deployment


@torch.inference_mode()
def check():
    from fastwam.datasets.lerobot.utils.normalizer import (
        LinearNormalizer,
        load_dataset_stats_from_json,
    )

    torch.set_num_threads(1)
    doc = load_manifest("robotwin", 100)
    norm = LinearNormalizer(
        {k: [{"key": "default"}] for k in ("action", "state")},
        False,
        "z-score",
        None,
        load_dataset_stats_from_json(str(STATS)),
    )
    policy = Deployment("cuda:0")
    errors = []
    for i, ep in enumerate(doc["validation"][::127]):
        rgb = [decode(ep, cam, 0, 1)[0] for cam in BENCH["robotwin"]["cameras"]]
        q = current_state(ep, 0)
        text = context("robotwin", PROMPT.format(task=ep["instruction"]))
        seed = 914 + i
        img = torch.from_numpy(compose(rgb, "robotwin")).permute(2, 0, 1)[None].to("cuda", DTYPE)
        state = norm.normalizers["state"]["default"].forward(torch.from_numpy(q))
        ref = policy.net.infer_action(
            prompt=None,
            input_image=img * (2 / 255) - 1,
            action_horizon=LENGTH,
            proprio=state,
            context=text,
            context_mask=torch.ones(len(text), dtype=torch.bool),
            seed=seed,
            num_inference_steps=10,
            rand_device="cpu",
        )["action"]
        expected = norm.normalizers["action"]["default"].backward(ref)
        pred = torch.from_numpy(policy(rgb, q, text, seed))
        errors.append((expected - pred).abs().max().item())
        print(ep["id"], "max abs error", errors[-1], flush=True)
        torch.testing.assert_close(pred, expected, atol=1e-5, rtol=1e-5)
    atomic(RUNS / "reports" / "robotwin-v3" / "parity.json", {"model": REFERENCE, "errors": errors})


if __name__ == "__main__":
    with store.lease():
        check()
