import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .config import CFG, DATA, OUT, STAGE, sha
from .transforms import letterbox, variants


def backgrounds():
    return CFG["backgrounds"][:3] if STAGE == "smoke" else CFG["backgrounds"]


def controls(ids):
    rng = np.random.default_rng(CFG["seed"])
    order = rng.permutation(ids).tolist()
    return dict(zip(order, order[1:] + order[:1]))


def prepare():
    DATA.mkdir(exist_ok=True, parents=True)
    folder = OUT / "manifests"
    folder.mkdir(exist_ok=True, parents=True)
    sources = Path("data/raw/sources.json")
    shutil.copyfile(sources, folder / "sources.json")
    items = {r["id"]: r for r in json.loads(sources.read_text())}
    ids = backgrounds()
    other = controls(ids)
    frames, pairs = [], []
    overview = Image.new("RGB", (3 * 224, (len(ids) // 3) * 248), "white")
    for index, bg in enumerate(ids):
        item = items[bg]
        raw = sources.parent / item["file_name"]
        if sha(raw) != item["sha256"]:
            raise ValueError(f"Source changed: {raw}")
        a, valid = letterbox(Image.open(raw))
        u, v = index % 3 * 224, index // 3 * 248
        overview.paste(Image.fromarray(a).resize((224, 224)), (u, v))
        ImageDraw.Draw(overview).text((u + 8, v + 226), str(bg), fill="black")
        Image.fromarray(valid).save(DATA / f"{bg}_valid.png")

        def frame(key, arr, condition, level):
            fid = f"{bg}_{key}"
            path = DATA / f"{fid}.png"
            Image.fromarray(arr).save(path)
            frames.append(
                dict(
                    frame_id=fid,
                    background=bg,
                    source=item["source"],
                    path=str(path),
                    sha256=sha(path),
                    transform=condition,
                    level=level,
                    seed=CFG["seed"],
                )
            )
            return fid

        base = frame("base", a, "base", 0)
        repeat = frame("repeat", a, "repeat", 0)
        for c, level, pixels, mask, border in variants(a, valid):
            if c == "object":
                obj = frame("object", pixels, c, level)
                continue
            fid = frame(f"{c}_{level}", pixels, c, level)
            pid = fid
            for tag, m in [("mask", mask), ("border", border)]:
                Image.fromarray(m).save(DATA / f"{pid}_{tag}.png")
            pairs.append(
                dict(
                    pair_id=pid,
                    frame_a=obj if c == "B" else base,
                    frame_b=fid,
                    background=bg,
                    condition=c,
                    level=level,
                )
            )
        for c, b in [("same", repeat), ("cross", f"{other[bg]}_base")]:
            pairs.append(
                dict(
                    pair_id=f"{bg}_{c}",
                    frame_a=base,
                    frame_b=b,
                    background=bg,
                    condition=c,
                    level=0,
                )
            )
    assert len(frames) == len(ids) * 21 and len(pairs) == len(ids) * 20
    pd.DataFrame(frames).to_csv(folder / "frames.csv", index=False)
    pd.DataFrame(pairs).to_csv(folder / "pairs.csv", index=False)
    overview.save(folder / "backgrounds.png")
    print(f"Prepared {len(frames)} frames, {len(pairs)} pairs")
