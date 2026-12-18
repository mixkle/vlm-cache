"""Build an offline review packet. Freeze only explicit decisions for this digest."""

import base64
import hashlib
import io
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import CONFIG as BASE
from .config import sha, write_json
from .context_data import CONFIG, MAN, REVIEW, read_csv, table
from .context_prompts import PROMPTS, contexts, jaccard, relation, semantic_vectors


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def check_images(images, splits):
    groups = {s: set(splits[s]) for s in ("train", "val", "test")}
    if (
        list(map(len, groups.values())) != [24, 12, 12]
        or len(set.union(*groups.values())) != 48
    ):
        raise ValueError("Source leakage or wrong split size")
    if (
        len(images) != 72
        or len({x["image_id"] for x in images}) != 72
        or len({x["image_sha256"] for x in images}) != 72
    ):
        raise ValueError("Image count/identity mismatch")
    if len(set(splits["smoke"])) != 8 or not set(splits["smoke"]) <= groups["train"]:
        raise ValueError("Smoke must be train only")
    if sum(x["source_id"] in splits["smoke"] for x in images) != 12:
        raise ValueError("Invalid smoke count")
    for x in images:
        mask = x["valid_token_mask"]
        if (
            x["source_id"] not in groups[x["split"]]
            or len(mask) != 256
            or "1" not in mask
            or set(mask) - set("01")
        ):
            raise ValueError("Invalid split or mask")
    strata = {x["stratum"] for x in images}
    if len(strata) != 12:
        raise ValueError("Invalid strata")
    for st in strata:
        rows = [r for r in images if r["stratum"] == st]
        base = [r for r in rows if r["transform"] == "base"]
        if (
            Counter(r["split"] for r in base) != {"train": 2, "val": 1, "test": 1}
            or len({x["source_id"] for x in base}) != 4
        ):
            raise ValueError("Invalid stratum allocation")
        variants = [r for r in rows if r["transform"] != "base"]
        if (
            sorted(r["transform"] for r in variants) != ["brightness90", "occlusion05"]
            or len({r["source_id"] for r in variants}) != 1
        ):
            raise ValueError("Invalid variant pair")
        if variants[0]["source_id"] not in {x["source_id"] for x in base}:
            raise ValueError("Missing variant source")


def inventory():
    files = [
        BASE,
        CONFIG,
        PROMPTS,
        Path("configs/context_images.json"),
        Path("configs/model_sha256.json"),
    ]
    files += [
        MAN / name
        for name in (
            "images.csv",
            "contexts.jsonl",
            "splits.json",
            "sources.json",
            "licenses.json",
            "semantic.npy",
        )
    ]
    return {str(f): sha(f) for f in files}


def review_packet():
    if (MAN / "frozen_manifest.json").exists():
        raise ValueError("Frozen run")
    REVIEW.mkdir(parents=True, exist_ok=True)
    frames = read_csv(MAN / "images.csv")
    check_images(frames, json.loads((MAN / "splits.json").read_text()))
    records = contexts()
    (MAN / "contexts.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records)
    )
    vec = semantic_vectors(records)
    if vec.shape != (26, 384) or not np.isfinite(vec).all():
        raise ValueError("Invalid sentence embeddings")
    np.save(MAN / "semantic.npy", vec)
    select = lambda r, keys: {k: r[k] for k in keys.split()}
    prompts = [
        select(
            r,
            "context_id label text intent axis opposite version token_count prefix_len smoke",
        )
        for r in records
    ]
    natural = [
        select(r, "source_id coco_id stratum split people vehicles tags")
        for r in frames
        if r["transform"] == "base"
    ]
    pairs = [
        {
            "context_a": a["context_id"],
            "context_b": b["context_id"],
            "relation": relation(a, b),
            "lexical_sim": jaccard(a, b),
            "semantic_sim": float(vec[i] @ vec[j]),
        }
        for (i, a), (j, b) in combinations(enumerate(records), 2)
        if a["intent"] and b["intent"]
    ]
    table(REVIEW / "context_review.csv", prompts)
    table(REVIEW / "image_labels.csv", natural)
    table(REVIEW / "context_pairs.csv", pairs)
    sheet = Image.new("RGB", (6 * 224, 8 * 248), "white")
    previews = {}
    for r in frames:
        im = Image.open(r["path"]).convert("RGB")
        if r["transform"] == "base":
            i = next(
                i for i, x in enumerate(natural) if x["source_id"] == r["source_id"]
            )
            x, y = i % 6 * 224, i // 6 * 248
            sheet.paste(im.resize((224, 224)), (x, y))
            ImageDraw.Draw(sheet).text(
                (x + 6, y + 226), r["source_id"] + "   " + r["split"], fill="black"
            )
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=86)
        previews.setdefault(r["source_id"], []).append(
            base64.b64encode(buf.getvalue()).decode()
        )
    sheet.save(REVIEW / "image_contact_sheet.png")
    key = digest(inventory())
    data = {"digest": key, "images": natural, "contexts": prompts, "previews": previews}
    html = (
        Path("scripts/context_review.html")
        .read_text()
        .replace(
            "__PAYLOAD__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        )
    )
    (REVIEW / "review.html").write_text(html)
    write_json(REVIEW / "packet.json", {"digest": key})
    report = f"""# 正式推理前复核

48 张原图，12 层各 4 张，训练、验证、测试按来源划分为 24 / 12 / 12。另有 24 张受控变体。冒烟测试只用训练集。

26 条前缀均为 32 Token，视觉起点为索引 {records[0]["prefix_len"]}（从 0 开始），视觉网格为 1 × 32 × 32。P0_alt 仅用于敏感性验证。

276 对中同义 24 对、对立 36 对、跨主题 216 对。相似度来自可变文本 Token 集合和冻结的 MiniLM。图片标签为 COCO 初始建议，尚未人工复核。

请用浏览器打开 review.html，核查分层和人物、交通工具标签及指令语义。若分层或文字需修改，请反馈编号并重新制表。确认后导出 approved.json 至此目录。此页面不启动推理。

清单 SHA256 为 `{key}`。
"""
    (REVIEW / "validation_report.md").write_text(report)
    print(report)


def validate_review(approval, frames, records, key):
    if approval.get("digest") != key or approval.get("reviewed") is not True:
        raise ValueError("Review missing or obsolete")
    labels = approval["labels"]
    if set(labels) != {r["source_id"] for r in frames} or sorted(
        approval["contexts"]
    ) != sorted(r["context_id"] for r in records):
        raise ValueError("Incomplete review")
    for item in labels.values():
        if set(item) != {"people", "vehicles"} or any(
            type(x) is not bool for x in item.values()
        ):
            raise ValueError("Invalid binary labels")


def freeze():
    files = inventory()
    approved = json.loads((REVIEW / "approved.json").read_text())
    frames = read_csv(MAN / "images.csv")
    check_images(frames, json.loads((MAN / "splits.json").read_text()))
    records = list(map(json.loads, (MAN / "contexts.jsonl").read_text().splitlines()))
    validate_review(approved, frames, records, digest(files))
    for frame in frames:
        if sha(Path(frame["path"])) != frame["image_sha256"]:
            raise ValueError("Reviewed image changed")
    out = MAN / "frozen_manifest.json"
    obj = {"files": files, "approval": approved}
    if out.exists() and json.loads(out.read_text()) != obj:
        raise ValueError("Refusing to replace frozen study")
    write_json(out, obj)
    print("Frozen", sha(out))


def frozen():
    path = MAN / "frozen_manifest.json"
    if not path.exists():
        raise ValueError("Human review and ctx-freeze required")
    obj = json.loads(path.read_text())
    if obj["files"] != inventory():
        raise ValueError("Frozen inputs changed")
    frames = read_csv(MAN / "images.csv")
    records = list(map(json.loads, (MAN / "contexts.jsonl").read_text().splitlines()))
    validate_review(obj["approval"], frames, records, digest(obj["files"]))
    for row in frames:
        row.update(obj["approval"]["labels"][row["source_id"]])
    return frames, records
