"""Keep training, simulator and build caches on the project volume."""

import os
import tempfile
from pathlib import Path

PROJECT = Path("/inspire/qb-ilm2/project/spatiotemporal-intelligence-research/ky26298")


def storage_env(repo: Path) -> dict[str, str]:
    # Leave other machines and checkouts outside this workspace untouched.
    if not repo.is_relative_to(PROJECT):
        return {}

    # multiprocessing appends /pymp-XXXXXXXX/listener-XXXXXXXX to TMPDIR.
    # A nested Artifacts path would exceed Linux's Unix socket address limit.
    tmp = PROJECT / ".nwt"
    cache = PROJECT / "Artifacts/NomosWAM/cache/tools"
    for directory in (tmp, cache):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not directory.resolve().is_relative_to(PROJECT) or not os.access(
            directory, os.W_OK | os.X_OK
        ):
            raise OSError(f"Expected a writable directory on the project volume: {directory}")
    return {
        "TMPDIR": str(tmp),
        "TMP": str(tmp),
        "TEMP": str(tmp),
        "XDG_CACHE_HOME": str(cache),
        "UV_CACHE_DIR": str(cache / "uv"),
        "UV_PYTHON_INSTALL_DIR": str(cache / "uv-python"),
        "PIP_CACHE_DIR": str(cache / "pip"),
        "npm_config_cache": str(cache / "npm"),
        "HF_HUB_CACHE": str(cache / "huggingface/hub"),
        "TORCH_HOME": str(cache / "torch"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
    }


def configure_storage(repo: Path) -> None:
    env = storage_env(repo)
    if env:
        os.environ.update(env)
        # tempfile may already have cached /tmp during imports.
        tempfile.tempdir = env["TMPDIR"]


if __name__ == "__main__":
    # scripts/storage_env.sh also works before the package is installed.
    for key, value in storage_env(Path(__file__).resolve().parents[2]).items():
        print(f"{key}={value}")
