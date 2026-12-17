import hashlib
import json
import os
from pathlib import Path

import yaml

CONFIG = Path("configs/rq1_qwen25vl3b.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
RUN = Path("runs") / os.environ.get("RUN_ID", "rq1_v1")
MODEL = Path("models") / CFG["model"].split("/")[-1]
DATA = Path("data/synthetic") / RUN.name
STAGE = os.environ.get("STAGE", "full")
OUT = RUN / STAGE


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint():
    files = [
        CONFIG,
        Path("configs/model_sha256.json"),
        Path("configs/coco.json"),
        Path(".cache/environment.txt"),
        *[
            Path("src/vlm_cache") / f"{mod}.py"
            for mod in ("modeling", "cache", "transforms", "config", "kv_metrics")
        ],
        Path("scripts/e0_smoke.py"),
    ]
    return hashlib.sha256("".join(sha(p) for p in files if p.exists()).encode()).hexdigest()
