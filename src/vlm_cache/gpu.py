import fcntl
import os
import subprocess
import sys
from pathlib import Path

from .config import CFG, RUN, write_json


def query(what):
    result = subprocess.check_output(
        ["nvidia-smi", f"--query-{what}", "--format=csv,noheader,nounits"], text=True
    )
    return [[v.strip() for v in row.split(",")] for row in result.splitlines() if row.strip()]


def snapshot():
    cards = query("gpu=index,uuid,memory.free,utilization.gpu,name,driver_version")
    pids = query("compute-apps=gpu_uuid,pid")
    return [
        dict(
            index=int(i),
            uuid=u,
            free=int(f),
            util=int(g),
            name=n,
            driver=d,
            processes=[p for device, p in pids if device == u],
        )
        for i, u, f, g, n, d in cards
    ]


def eligible(cards):
    threshold = CFG["gpu"]
    return sorted(
        (
            c
            for c in cards
            if c["free"] >= threshold["free_mib"]
            and c["util"] <= threshold["max_util"]
            and not c["processes"]
        ),
        key=lambda c: (-c["free"], c["index"]),
    )


def launch(command):
    cards = snapshot()
    for card in cards:
        print(card, flush=True)
    for card in eligible(cards):
        lock = Path(".cache") / (card["uuid"] + ".lock")
        lock.parent.mkdir(exist_ok=True)
        with lock.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if card["uuid"] not in [c["uuid"] for c in eligible(snapshot())]:
                continue
            if not command:
                return 0
            write_json(RUN / os.getenv("STAGE", "full") / "gpu.json", card)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"], GPU_INDEX=str(card["index"]))
            return subprocess.call([sys.executable, *command], env=env, pass_fds=(handle.fileno(),))
    print("No idle GPU available. Exiting immediately.", file=sys.stderr)
    return 75
