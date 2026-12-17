from pathlib import Path
import json
import re
import zipfile
from io import BytesIO

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from .config import RUN, sha, write_json, fingerprint
from .transforms import letterbox

PLAN = Path("configs/temporal.yaml")
P = yaml.safe_load(PLAN.read_text())
E2 = RUN / "e2"
E3 = RUN / "e3"
E4 = RUN / "e4"
RAW = Path("data/cdnet")
FRAMES = RAW / RUN.name


def prerequisites(*stages):
    for stage in stages:
        passed = json.loads((RUN / stage / "passed.json").read_text())
        if passed["fingerprint"] != fingerprint():
            raise ValueError(f"Please repeat {stage} after configuration changes")
        if stage in ("e2", "e3", "e4") and passed["plan"] != sha(PLAN):
            raise ValueError(f"Repeat {stage} with this temporal plan")


def begin(folder):
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "passed.json").unlink(missing_ok=True)
    (folder / "protocol.yaml").write_bytes(PLAN.read_bytes())


def finish(folder, **info):
    write_json(folder / "passed.json", dict(fingerprint=fingerprint(), plan=sha(PLAN), **info))


def pairs_for(ids):
    rng = np.random.default_rng(P["seed"])
    result = []
    n = P["frames"]
    for scene, frames in ids.items():

        def add(i, j, control, other=scene):
            offset = j - i if other == scene else None
            result.append(
                dict(
                    pair_id=f"{frames[i]}__{ids[other][j]}",
                    frame_a=frames[i],
                    frame_b=ids[other][j],
                    sequence_id=scene,
                    sequence_b=other,
                    condition=control,
                    delta=offset,
                    delta_frames=offset * P["stride"] if offset is not None else None,
                    camera_motion="fixed",
                    split=P["sequences"][scene][1],
                )
            )

        for d in [0, *P["deltas"]]:
            for i in range(n - d):
                add(i, i + d, "temporal" if d else "same")
        far = [(i, j) for i in range(n) for j in range(i + 24, n)]
        for idx in rng.choice(len(far), P["control_count"], replace=False):
            add(*far[idx], "far")
        for i in rng.choice(n, P["control_count"], replace=False):
            add(i, int(rng.integers(n)), "cross", rng.choice(sorted(set(ids) - {scene})))
    return pd.DataFrame(result)


def prepare():
    prerequisites("e0")
    begin(E2)
    folder = E2 / "manifests"
    folder.mkdir(exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    records = json.loads((RAW / "sources.json").read_text())
    pinned = Path("configs/cdnet.json")
    if pinned.exists() and json.loads(pinned.read_text()) != records:
        raise ValueError("CDnet archives have changed")
    write_json(folder / "sources.json", records)
    frames = []
    ids = {}
    for record in records:
        name = record["name"]
        path = RAW / f"{name}.zip"
        if sha(path) != record["sha256"]:
            raise ValueError(name)
        ids[name] = []
        with zipfile.ZipFile(path) as z:
            files = {
                int(m.group(1)): f
                for f in z.namelist()
                if "__MACOSX" not in f and (m := re.search(r"(?:^|/)input/in(\d+)\.jpg$", f, re.I))
            }
            first = (record["start"] + record["end"] - (P["frames"] - 1) * P["stride"]) // 2
            for i in range(P["frames"]):
                idx = first + i * P["stride"]
                assert record["start"] <= idx <= record["end"]
                fid = f"cd_{name}_{idx:06}"
                src = Image.open(BytesIO(z.read(files[idx])))
                a, valid = letterbox(src)
                target = FRAMES / f"{fid}.png"
                Image.fromarray(a).save(target)
                if not i:
                    mask = valid
                    Image.fromarray(mask).save(FRAMES / f"{name}_valid.png")
                assert np.array_equal(mask, valid)
                ids[name].append(fid)
                frames.append(
                    dict(
                        frame_id=fid,
                        sequence_id=name,
                        source=record["source"],
                        sample_index=i,
                        frame_index=idx,
                        frame_path=files[idx],
                        path=str(target),
                        sha256=sha(target),
                        split=P["sequences"][name][1],
                        camera_motion="fixed",
                        timestamp=None,
                    )
                )
    pairs = pairs_for(ids)
    assert (
        len(frames) == 240
        and pairs.pair_id.is_unique
        and len(pairs[pairs.condition == "temporal"]) == 1014
    )
    pd.DataFrame(frames).to_csv(folder / "frames.csv", index=False)
    pairs.to_csv(folder / "pairs.csv", index=False)
    print("Prepared", len(frames), "CDnet frames and", len(pairs), "pairs including controls")
