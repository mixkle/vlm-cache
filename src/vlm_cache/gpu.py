import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import CFG, RUN, write_json


def query(what):
    result = subprocess.check_output(
        ["nvidia-smi", f"--query-{what}", "--format=csv,noheader,nounits"], text=True
    )
    return [
        [v.strip() for v in row.split(",")]
        for row in result.splitlines()
        if row.strip()
    ]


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


def _claim(cards, command):
    """Return None only for contention, keeping a child's exit status unambiguous."""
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
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=card["uuid"],
                GPU_INDEX=str(card["index"]),
            )
            print(
                f"{datetime.now().astimezone().isoformat()} GPU {card['index']} selected for {command}",
                flush=True,
            )
            return subprocess.call(
                [sys.executable, *command], env=env, pass_fds=(handle.fileno(),)
            )
    return None


def launch(command, *, wait_seconds=None):
    if wait_seconds is not None and wait_seconds <= 0:
        raise ValueError("Polling interval must be positive")
    next_log = 0
    while True:
        try:
            cards = snapshot()
            if wait_seconds is not None:
                write_json(
                    RUN / "watch_gpu.json",
                    {
                        "checked_at": datetime.now()
                        .astimezone()
                        .isoformat(timespec="seconds"),
                        "stage": os.environ["STAGE"],
                        "interval_seconds": wait_seconds,
                        "cards": cards,
                    },
                )
            if time.monotonic() >= next_log:
                for card in cards:
                    print(card, flush=True)
            code = _claim(cards, command)
        except subprocess.CalledProcessError as exc:
            # Only retry failures from nvidia-smi. Child exit codes are returned by call().
            if wait_seconds is None:
                raise
            print(f"GPU query failed: {exc}. Retrying in {wait_seconds}s", flush=True)
            time.sleep(wait_seconds)
            continue
        if code is not None:
            return code
        if wait_seconds is None:
            print("No idle GPU available. Exiting immediately.", file=sys.stderr)
            return 75
        if time.monotonic() >= next_log:
            print(
                f"{datetime.now().astimezone().isoformat()} Waiting for idle GPU, checking every {wait_seconds}s",
                flush=True,
            )
            next_log = time.monotonic() + 300
        time.sleep(wait_seconds)
