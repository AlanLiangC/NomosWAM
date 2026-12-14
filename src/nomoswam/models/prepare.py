"""Use FastWAM's interpolation policy, while avoiding any implicit downloads."""

import os
import subprocess
import sys

import torch
import yaml

from nomoswam.config import BACKBONE, BENCH, RUNTIME, VENDOR, WAN, WAN_ID, fastwam_env
from nomoswam.data.samples import text_file


def model_args(bench, conditioned=False):
    cfg = yaml.safe_load((VENDOR / "configs/model/fastwam.yaml").read_text())
    for name in ("action_dit_config", "video_dit_config"):
        cfg[name].update(action_dim=BENCH[bench]["action_dim"], use_gradient_checkpointing=False)
    cfg["video_dit_config"]["action_conditioned"] = conditioned
    cfg.update(tokenizer_model_id=WAN_ID, redirect_common_files=False)
    return cfg


def encoder(device):
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    net = _load_registered_model(
        str(WAN / "models_t5_umt5-xxl-enc-bf16.pth"), "wan_video_text_encoder", torch.bfloat16, device
    ).eval()
    tokenizer = HuggingfaceTokenizer(name=str(WAN / "google/umt5-xxl"), seq_len=128, clean="whitespace")
    return net, tokenizer


@torch.no_grad()
def encode(text, t5, device):
    net, tokenizer = t5
    ids, mask = tokenizer([text], return_mask=True, add_special_tokens=True)
    x = net(ids.to(device), mask.bool().to(device))
    return {"context": x[0].cpu(), "mask": mask[0].bool()}


def prepare_weights(device="cuda"):
    fastwam_env()
    RUNTIME.mkdir(exist_ok=True, parents=True)
    if not BACKBONE.exists():
        f = RUNTIME / "wan-local.yaml"
        f.write_text(yaml.safe_dump(model_args("libero")))
        script = VENDOR / "scripts/preprocess_action_dit_backbone.py"
        tmp = BACKBONE.with_suffix(".tmp")
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--model-config",
                str(f),
                "--output",
                str(tmp),
                "--device",
                device,
                "--dtype",
                "bfloat16",
            ],
            check=True,
            env={**os.environ, "PYTHONPATH": str(VENDOR / "src")},
        )
        tmp.replace(BACKBONE)
    if not all(text_file(k, "", True).is_file() for k in BENCH):
        payload = encode("", encoder(device), device)
        for k in BENCH:
            f = text_file(k, "", True)
            f.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, f)
