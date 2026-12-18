"""Serialize complete Qwen inputs and keep only the instruction variable."""

import json
from pathlib import Path

from .config import CFG, MODEL, sha
from .context_data import CTX, download

PROMPTS = Path("configs/context_prompts.jsonl")


def inputs(processor, image, text, suffix=None):
    messages = [
        {"role": "system", "content": CFG["system"]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image", "image": image},
                {"type": "text", "text": suffix or CTX["suffix"]},
            ],
        },
    ]
    serialized = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return processor(
        text=[serialized], images=[image], padding=False, return_tensors="pt"
    )


def check_contexts(records):
    expected = {"P0", "P0_alt"} | {f"H{i}.{v}" for i in range(1, 9) for v in (1, 2, 3)}
    if (
        {x["context_id"] for x in records} != expected
        or len(records) != 26
        or len({x["text"] for x in records}) != 26
    ):
        raise ValueError("Incomplete or duplicate contexts")
    fixed = set()
    for row in records:
        ids = row["input_ids"]
        start = row["start"]
        stop = start + CTX["tokens"]
        pos = row["prefix_len"]
        if (
            ids[start:stop] != row["token_ids"]
            or len(row["token_ids"]) != CTX["tokens"]
            or stop != pos - 1
        ):
            raise ValueError(f"Instruction length/placement: {row['context_id']}")
        if (
            ids[pos - 1] != 151652
            or ids[pos : pos + 256] != [151655] * 256
            or ids[pos + 256] != 151653
        ):
            raise ValueError("Invalid visual tokens")
        fixed.add((tuple(ids[:start]), tuple(ids[stop:]), pos))
    if len(fixed) != 1:
        raise ValueError("Template or visual indices changed")


def contexts():
    from PIL import Image
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    dummy = Image.new("RGB", (448, 448))
    rows = []
    for r in map(json.loads, PROMPTS.read_text().splitlines()):
        key = r["context_id"]
        idx, v = map(int, key[1:].split(".")) if key.startswith("H") else (0, 0)
        batch = inputs(proc, dummy, r["text"])
        ids = batch.input_ids[0].tolist()
        tokens = proc.tokenizer.encode(r["text"], add_special_tokens=False)
        pos = ids.index(151655)
        if not batch.attention_mask.all() or batch.image_grid_thw.tolist() != [
            [1, 32, 32]
        ]:
            raise ValueError("Unexpected mask/grid")
        rows.append(
            dict(
                **r,
                token_ids=tokens,
                token_count=len(tokens),
                prefix_len=pos,
                start=pos - 1 - len(tokens),
                input_ids=ids,
                template=sha(MODEL / "chat_template.json"),
                intent=idx,
                axis=(idx + 1) // 2,
                opposite=idx + (1 if idx % 2 else -1) if idx else 0,
                version=v,
                smoke=key == "P0" or (0 < idx <= 4 and v <= 2),
            )
        )
    check_contexts(rows)
    return rows


def relation(a, b):
    if a["intent"] == b["intent"]:
        return "same"
    return "opposite" if a["axis"] == b["axis"] else "unrelated"


def jaccard(a, b):
    x, y = set(a["token_ids"]), set(b["token_ids"])
    return len(x & y) / len(x | y)


def semantic_vectors(records):
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = CTX["semantic"]
    folder = Path("models") / spec["name"].split("/")[-1]
    for name, digest in spec["files"].items():
        url = f"https://www.modelscope.cn/models/{spec['name']}/resolve/{spec['revision']}/{name}"
        download(url, folder / name, digest)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval()
    batch = tok([x["text"] for x in records], return_tensors="pt", padding=True)
    with torch.inference_mode():
        m = batch.attention_mask.unsqueeze(-1)
        pooled = (model(**batch).last_hidden_state * m).sum(1) / m.sum(1)
        vectors = torch.nn.functional.normalize(pooled, dim=1)
    return vectors.numpy()
