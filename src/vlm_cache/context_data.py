"""COCO sampling and source-locked splits for the context study."""

import csv
import json
import random
import subprocess
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .config import sha, write_json
from .transforms import letterbox

CONFIG = Path("configs/context_offset_v1.yaml")
CTX = yaml.safe_load(CONFIG.read_text())
ROOT = Path("runs") / CTX["run_id"]
DATA = Path("data") / CTX["run_id"]
MAN = ROOT / "manifests"
REVIEW = ROOT / "review"
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
VEHICLES = set(
    ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"]
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def download(url, path, digest=None, byte_range=None):
    if path.is_file() and (not digest or sha(path) == digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".partial")
    args = [
        "curl",
        "-fsSL",
        "--retry",
        "4",
        "--connect-timeout",
        "20",
        "--max-time",
        "600",
    ]
    if byte_range:
        args += ["--range", byte_range]
    subprocess.run([*args, url, "-o", str(part)], check=True)
    if digest and sha(part) != digest:
        raise ValueError(f"Checksum mismatch: {url}")
    part.replace(path)


def annotations():
    # Local ZIP header + compressed instances_val2017.json from the COCO 2017 archive.
    path = DATA / "instances.part"
    download(
        f"{COCO}/annotations/annotations_trainval2017.zip",
        path,
        digest="d3b21fe13c9a6a0873483772f25dd18509cf90e3ce4215e5274bef1d8d5e3266",
        byte_range="152757923-159287045",
    )
    buf = path.read_bytes()
    if len(buf) != 6529123 or not buf.startswith(
        b"annotations/instances_val2017.json", 30
    ):
        raise ValueError("Unexpected COCO archive layout")
    raw = zlib.decompress(buf[-6529031:], -15)
    if zlib.crc32(raw) != 781945669:
        raise ValueError("Invalid COCO instances CRC")
    return json.loads(raw)


def sample(ann):
    cats = {a["id"]: a["name"] for a in ann["categories"]}
    labels = defaultdict(Counter)
    areas = defaultdict(list)
    for a in ann["annotations"]:
        if not a["iscrowd"]:
            areas[a["image_id"]].append((cats[a["category_id"]], a["area"]))
            labels[a["image_id"]][cats[a["category_id"]]] += 1
    rules = json.loads(Path("configs/context_images.json").read_text())
    rng = random.Random(CTX["seed"])
    pool = sorted(ann["images"], key=lambda x: x["id"])
    rng.shuffle(pool)
    chosen = {}
    for i, (name, rule) in enumerate(rules.items()):
        group = []
        for rec in pool:
            key = rec["id"]
            tags = labels[key]
            if key in chosen or max(rec["height"], rec["width"]) > 2 * min(
                rec["height"], rec["width"]
            ):
                continue
            if tags["person"] != rule.get("people", tags["person"]) or tags[
                "person"
            ] < rule.get("people_min", 0):
                continue
            if len(tags) < rule.get("classes_min", 0) or (
                "any" in rule and not tags.keys() & set(rule["any"])
            ):
                continue
            if "min_area_ratio" in rule:
                threshold = rule["min_area_ratio"] * rec["height"] * rec["width"]
                visible = sum(
                    c in rule.get("any", ["person"]) and area >= threshold
                    for c, area in areas[key]
                )
                if visible < rule.get("people_min", 1):
                    continue
            slot = len(group)
            split = ("train", "train", "val", "test")[slot]
            chosen[key] = {
                "coco_id": key,
                "source_id": f"s{key:06d}",
                "stratum": name,
                "split": split,
                "augmented": slot == (0, 2, 3)[i % 3],
                "people": int("person" in tags),
                "vehicles": int(bool(VEHICLES & tags.keys())),
                "tags": " | ".join(sorted(tags)),
                "filename": rec["file_name"],
                "license_id": rec["license"],
                "url": f"{COCO}/val2017/{rec['file_name']}",
                "flickr": rec["flickr_url"],
            }
            group.append(key)
            if len(group) == 4:
                break
        if len(group) != 4:
            raise ValueError(f"Insufficient images in {name}")
    return list(chosen.values())


def generate_frames(arr, valid):
    yield "base", arr
    b = arr.copy()
    b[valid] = np.clip(np.rint(arr[valid].astype(np.float32) * 0.9), 0, 255)
    yield "brightness90", b
    yy, xx = np.where(valid)
    side = round(np.sqrt(0.05 * len(yy)))
    x = xx.min() + (int(np.ptp(xx)) + 1 - side) // 2
    y = yy.min() + (int(np.ptp(yy)) + 1 - side) // 2
    b = arr.copy()
    b[y : y + side, x : x + side] = (30, 105, 220)
    yield "occlusion05", b


def materialize(item):
    raw = Path("data/raw") / item["filename"]
    download(item["url"], raw, item.get("raw_sha256"))
    with Image.open(raw) as im:
        arr, valid = letterbox(im)
    mask = valid.reshape(16, 28, 16, 28).all(axis=(1, 3)).flatten()
    item["raw_sha256"] = sha(raw)
    rows = []
    for key, frame in generate_frames(arr, valid):
        if not item["augmented"] and key != "base":
            break
        iid = f"{item['source_id']}_{key}"
        path = DATA / f"{iid}.png"
        Image.fromarray(frame).save(path)
        rows.append(
            dict(
                **item,
                image_id=iid,
                path=str(path),
                transform=key,
                image_sha256=sha(path),
                valid_token_mask="".join(map(str, mask.astype(int))),
                grid_thw="[1,32,32]",
            )
        )
    return rows


def prepare_data():
    ann = annotations()
    sources = sample(ann)
    if (MAN / "sources.json").exists():
        old = {
            x["coco_id"]: x["raw_sha256"]
            for x in json.loads((MAN / "sources.json").read_text())
        }
        for x in sources:
            if x["coco_id"] in old:
                x["raw_sha256"] = old[x["coco_id"]]
    with ThreadPoolExecutor(6) as pool:
        rows = [row for group in pool.map(materialize, sources) for row in group]
    write_json(MAN / "sources.json", sources)
    write_json(MAN / "licenses.json", ann["licenses"])
    table(MAN / "images.csv", rows)
    splits = {
        s: [x["source_id"] for x in sources if x["split"] == s]
        for s in ["train", "val", "test"]
    }
    train = [x for x in sources if x["split"] == "train"]
    smoke = [
        x["source_id"]
        for aug, count in [(True, 2), (False, 6)]
        for x in [t for t in train if t["augmented"] == aug][:count]
    ]
    write_json(MAN / "splits.json", dict(**splits, smoke=smoke))
    print(f"COCO: {len(rows)} frames, {len(sources)} independent images")
