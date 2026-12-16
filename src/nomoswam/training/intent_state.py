"""Strict ZeRO-2 resume for the fixed, pretrained video tower in intent stage 1."""

from contextlib import contextmanager

from nomoswam.config import WAN, digest


def base_signature():
    files = [WAN / "Wan2.2_VAE.pth", *sorted(WAN.glob("diffusion_pytorch_model*.safetensors"))]
    return digest([(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files])


def frozen_keys(model):
    # MoT and dit share the video expert. Removing the first name only still
    # serializes the entire tower under its aliases.
    return {k for k, p in model.named_parameters(remove_duplicate=False) if not p.requires_grad}


@contextmanager
def omit_base(model):
    if model.stage != 1:
        raise ValueError("The second stage also freezes learned weights")
    frozen = frozen_keys(model)
    if any(
        not k.startswith(("core.video_expert.", "core.mot.", "core.dit.", "core.vae.")) for k in frozen
    ):
        raise ValueError("Unexpected frozen weights")

    def strip(module, state, prefix, metadata):
        for key in frozen:
            state.pop(prefix + key, None)

    with model.register_state_dict_post_hook(strip):
        yield


def restore_with_base(src, dst):
    """Keep only the original frozen parameters. Require every trained weight and buffer."""
    if dst.stage != 1:
        raise ValueError("Wrong stage for compact intent state")
    initial = dst.state_dict()
    expected = set(initial) - frozen_keys(dst)
    if set(src) != expected:
        raise ValueError(f"Incompatible compact state: {sorted(expected ^ set(src))[:4]}")
    initial.update(src)
    dst.load_state_dict(initial, strict=True)


@contextmanager
def one_model_read(engine, file):
    """Reuse the model deserialized by ZeRO-2's validation in this restore only.

    DeepSpeed 0.18.5 SDLoaderBase.check_ckpt_list reads the same single MP file
    as SDLoaderBase.load. Both map its storage onto CPU and the check only reads
    mp_world_size. Never cache optimizer shards or change the process-wide loader.
    """
    from pathlib import Path

    original = engine.load
    cached = None

    def load(path, map_location=None):
        nonlocal cached
        if Path(path) != file or not callable(map_location):
            return original(path, map_location=map_location)
        if cached is None:
            cached = original(path, map_location=map_location)
            return cached
        value, cached = cached, None
        return value

    had_override = "load" in vars(engine)
    engine.load = load
    try:
        yield
    finally:
        if had_override:
            engine.load = original
        else:
            del engine.load
