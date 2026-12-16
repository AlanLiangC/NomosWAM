"""Repository paths and the versioned experimental protocol."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party/FastWAM"
sys.path.insert(0, str(VENDOR / "src"))
RUNS = Path(os.getenv("NOMOS_RUNS", ROOT / "runs")).resolve()
RUNTIME = Path(os.getenv("NOMOS_RUNTIME", ROOT / ".runtime")).resolve()
DATA = Path(
    os.getenv("DATA_ROOT", "/inspire/dataset/fastwam-robotwin-libero/version-20260810")
).resolve()
MODEL_ROOT = Path(os.getenv("MODEL_ROOT", ROOT.parents[1] / "pure_checkpoints")).resolve()
WAN_ID = "Wan-AI/Wan2.2-TI2V-5B"
WAN = MODEL_ROOT / WAN_ID
BACKBONE = RUNTIME / "ActionDiT.pt"
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def config(name):
    return yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())


BENCH = config("data/benchmarks")
TRAIN = config("experiment/default")
MODEL = config("model/wan")
EVAL = config("evaluation/protocol")
INTENT = config("experiment/intent")
VARIANTS = {**TRAIN["variants"], "E1": INTENT["E1"]}
RT = VENDOR / "third_party/RoboTwin"


def read(file):
    return json.loads(Path(file).read_text())


def atomic(file, value):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False, mode="w") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    os.replace(f.name, file)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def fastwam_env():
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(MODEL_ROOT),
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        TOKENIZERS_PARALLELISM="false",
    )
