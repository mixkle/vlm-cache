"""Independent visual prefill with a reviewed instruction and a scoped decoder hook."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from .cache import ALIGN, load_visual_cache, save_visual_cache
from .config import CFG, MODEL, sha, write_json
from .context_data import CTX, MAN, ROOT, read_csv, table
from .context_prompts import inputs
from .context_review import digest, frozen
from .modeling import extract_visual_kv, load_model


def fingerprint():
    import transformers

    files = [
        MAN / "frozen_manifest.json",
        Path("scripts/c_collect_caches.py"),
        Path("scripts/c0_context_sanity.py"),
    ]
    files += [
        Path("src/vlm_cache") / (name + ".py")
        for name in (
            "cache",
            "modeling",
            "context_cache",
            "context_prompts",
            "context_data",
        )
    ]
    return digest(
        [torch.__version__, transformers.__version__, *[sha(f) for f in files]]
    )


def analysis_fingerprint():
    code = list(Path("src/vlm_cache").glob("offset_*.py"))
    code += [
        Path("src/vlm_cache") / (name + ".py")
        for name in ("context_offsets", "context_report", "context_review")
    ]
    code += [
        Path("scripts") / name
        for name in ("c_analyze.py", "c_report.py", "c_verify.py")
    ]
    return digest([sha(p) for p in sorted(code)])


def require(stage, marker="passed"):
    p = ROOT / stage / (marker + ".json")
    if not p.exists() or json.loads(p.read_text())["fingerprint"] != fingerprint():
        raise ValueError(f"Missing or obsolete {stage}/{marker}")
    obj = json.loads(p.read_text())
    if (
        marker != "collected"
        and stage != "c0"
        and obj.get("analysis") != analysis_fingerprint()
    ):
        raise ValueError("Analysis code changed. Recompute analysis before continuing.")
    return obj


def mark(stage, marker="passed", **values):
    write_json(
        ROOT / stage / (marker + ".json"),
        dict(fingerprint=fingerprint(), analysis=analysis_fingerprint(), **values),
    )


def cohort(stage):
    frames, contexts = frozen()
    if stage in ("smoke", "c0"):
        smoke = json.loads((MAN / "splits.json").read_text())["smoke"]
        frames = [r for r in frames if r["source_id"] in smoke]
        contexts = [r for r in contexts if r["smoke"]]
        temporary = ("train",) * 4 + ("val", "val", "test", "test")
        for r in frames:
            r["split"] = temporary[smoke.index(r["source_id"])]
    return {r["image_id"]: r for r in frames}, {r["context_id"]: r for r in contexts}


def mask(frame):
    return np.array(list(frame["valid_token_mask"])) == "1"


def check_alignment(a, b, start, allow_suffix=False):
    end = a["visual_idx"][-1] + 2
    for key in ALIGN:
        if key == "input_ids":
            x, y = a[key][0], b[key][0]
            stop = a["visual_idx"][0] - 1
            ok = (
                (x[:end] == y[:end])
                if allow_suffix
                else (x[:start] == y[:start] and x[stop:] == y[stop:])
            )
        elif allow_suffix and key in ("position_ids", "attention_mask"):
            ok = np.array_equal(
                np.asarray(a[key])[..., :end], np.asarray(b[key])[..., :end]
            )
        else:
            ok = a[key] == b[key]
        if not ok:
            raise ValueError(f"Misaligned visual prefill: {key}")


def relative(x, y):
    return float((x.float() - y.float()).norm() / x.float().norm().clamp_min(1e-12))


def embedding_check(x, y):
    if (
        x.shape != y.shape
        or not torch.isfinite(y).all()
        or relative(x, y) > CTX["tolerance"]
    ):
        raise ValueError("Visual embedding changed across contexts")


def prepare_model():
    import transformers

    frozen()
    if shutil.disk_usage(ROOT).free < CTX["min_disk_gib"] * 2**30:
        raise RuntimeError("Insufficient disk headroom")
    if (torch.__version__, transformers.__version__) != (
        "2.5.1+cu121",
        "4.53.3",
    ) or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            f"Check torch/transformers/BF16: {torch.__version__} {transformers.__version__}"
        )
    for name, expected in json.loads(
        Path("configs/model_sha256.json").read_text()
    ).items():
        if sha(MODEL / name) != expected:
            raise ValueError(f"Model checksum: {name}")
    model, proc = load_model()
    model.study_fingerprint = fingerprint()
    write_json(
        ROOT / "environment.json",
        dict(
            torch=torch.__version__,
            transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(),
            revision=CFG["revision"],
            semantic_revision=CTX["semantic"]["revision"],
        ),
    )
    return model, proc


@torch.inference_mode()
def prefill(model, processor, frame, context, suffix=None):
    path = Path(frame["path"])
    if sha(path) != frame["image_sha256"]:
        raise ValueError(f"Image changed: {path}")
    data = inputs(processor, Image.open(path).convert("RGB"), context["text"], suffix)
    if not suffix and data.input_ids[0].tolist() != context["input_ids"]:
        raise ValueError("Serialized prompt changed")
    idx = (data.input_ids[0] == 151655).nonzero().flatten().to("cuda")
    captured = []

    def capture(module, args, kwargs):
        captured.append(kwargs["inputs_embeds"][0].index_select(0, idx).detach())

    handle = model.model.language_model.register_forward_pre_hook(
        capture, with_kwargs=True
    )
    try:
        cache, meta = extract_visual_kv(model, data.to("cuda"))
    finally:
        handle.remove()
    if (
        len(captured) != 1
        or tuple(captured[0].shape) != (256, 2048)
        or meta["dtype"] != "torch.bfloat16"
    ):
        raise ValueError("Unexpected decoder input")
    emb = captured[0].cpu()
    if not torch.isfinite(emb).all() or not emb.any():
        raise ValueError("Invalid visual embedding")
    meta.update(image_id=frame["image_id"], context_id=context["context_id"])
    return cache, meta, emb


def path_for(stage, i, c):
    return ROOT / stage / "cache" / i / (c + ".safetensors")


def embedding_path(stage, i):
    return path_for(stage, i, "embedding")


def expected_pairs(stage, frames, contexts):
    return [
        (i, c)
        for i, r in frames.items()
        for c in contexts
        if c != "P0_alt" or (r["split"] == "test" and r["transform"] == "base")
    ]


def collect(stage):
    require("smoke" if stage == "full" else "c0")
    for marker in ("collected", "c1", "c2", "reported", "passed", "verification"):
        (ROOT / stage / (marker + ".json")).unlink(missing_ok=True)
    frames, contexts = cohort(stage)
    model, proc = prepare_model()
    samples = expected_pairs(stage, frames, contexts)
    rows, repeat = [], []
    base = None
    for i, c in samples:
        path = path_for(stage, i, c)
        ep = embedding_path(stage, i)
        identity = dict(fingerprint=model.study_fingerprint, image_id=i, context_id=c)
        try:
            cache, meta = load_visual_cache(path, identity)
            if meta["embedding_sha"] != sha(ep):
                raise ValueError("Invalid embedding checksum")
            emb = load_file(ep)["embedding"]
        except (OSError, ValueError, KeyError, SafetensorError) as exc:
            if path.exists():
                print("Rebuilding", i, c, exc)
            cache, meta, emb = prefill(model, proc, frames[i], contexts[c])
            if c == "P0":
                ep.parent.mkdir(exist_ok=True, parents=True)
                tmp = ep.with_suffix(".part")
                save_file(dict(embedding=emb), tmp)
                tmp.replace(ep)
            else:
                embedding_check(load_file(ep)["embedding"], emb)
            meta["embedding_sha"] = sha(ep)
            save_visual_cache(cache, meta, path)
            meta["tensor_sha256"] = sha(path)
        if base is None:
            base = meta
        check_alignment(base, meta, contexts[c]["start"])
        if meta["input_ids"][0] != contexts[c]["input_ids"]:
            raise ValueError("Wrong prompt in cache")
        rows.append(
            dict(
                image_id=i,
                source_id=frames[i]["source_id"],
                context_id=c,
                prefix_len=meta["visual_idx"][0],
                visual_grid=str(meta["image_grid_thw"]),
                cache_path=str(path),
                checksum=meta["tensor_sha256"],
                embedding_sha=meta["embedding_sha"],
                prefill_ms=meta["prefill_ms"],
                peak_mib=meta["peak_mib"],
            )
        )
        if (
            stage == "full"
            and contexts[c]["smoke"]
            and frames[i]["source_id"]
            in json.loads((MAN / "splits.json").read_text())["smoke"]
        ):
            prev, _ = load_visual_cache(path_for("smoke", i, c), identity)
            repeat.append(
                dict(
                    image_id=i,
                    context_id=c,
                    **{key: relative(prev[key], cache[key]) for key in cache},
                )
            )
        if len(rows) % 25 == 0:
            print(stage, len(rows), "/", len(samples))
    folder = ROOT / stage / "metrics"
    table(folder / "cache_manifest.csv", rows)
    if stage == "full":
        table(folder / "smoke_consistency.csv", repeat)
        if (
            len(repeat) != 108
            or max(max(r["K"], r["V"]) for r in repeat) > CTX["tolerance"]
        ):
            raise ValueError("Smoke/full inconsistency")
    verify_caches(stage)
    mark(stage, "collected", count=len(rows))


def verify_caches(stage):
    frames, contexts = cohort(stage)
    expected = set(expected_pairs(stage, frames, contexts))
    rows = read_csv(ROOT / stage / "metrics/cache_manifest.csv")
    if (
        len(rows) != {"full": 1812, "smoke": 108}[stage]
        or {(r["image_id"], r["context_id"]) for r in rows} != expected
    ):
        raise ValueError("Missing cache samples")
    fp = fingerprint()
    checked = set()
    for r in rows:
        i, c = r["image_id"], r["context_id"]
        path = path_for(stage, i, c)
        m = json.loads(path.with_suffix(".json").read_text())
        if (
            m["fingerprint"] != fp
            or m["image_id"] != i
            or m["context_id"] != c
            or not sha(path) == m["tensor_sha256"] == r["checksum"]
        ):
            raise ValueError(f"Cache verification failed {path}")
        if i not in checked:
            if sha(embedding_path(stage, i)) != r["embedding_sha"]:
                raise ValueError(f"Bad embedding {i}")
            checked.add(i)
