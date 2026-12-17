"""Visual decoder cache and identity checks. All tensors on disk are [L,H,N,D]."""
import json

import torch
from safetensors.torch import load_file, save_file

from .config import sha, write_json

ALIGN = (
    "input_ids",
    "attention_mask",
    "image_grid_thw",
    "position_ids",
    "rope_delta",
    "visual_idx",
    "grid",
    "dtype",
    "fingerprint",
)


def layers_of(cache):
    if hasattr(cache, "to_legacy_cache"):
        return cache.to_legacy_cache()
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache, strict=True))
    if isinstance(cache, (tuple, list)):
        return cache
    raise TypeError(f"Unsupported KV cache: {type(cache)}")


def validate_pair_alignment(a, b):
    for key in ALIGN:
        if key not in a or key not in b or a[key] != b[key]:
            raise ValueError(f"Pair mismatch: {key}")


def validate_cache(cache, meta):
    if set(cache) != {"K", "V"}:
        raise ValueError("Expected K and V")
    for t in cache.values():
        if list(t.shape) != meta["shape"] or str(t.dtype) != meta["dtype"]:
            raise ValueError("Invalid KV shape or dtype")
        if not torch.isfinite(t).all():
            raise ValueError("Non-finite KV")


def save_visual_cache(cache, meta, path):
    validate_cache(cache, meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    save_file(cache, tmp)
    tmp.replace(path)
    write_json(path.with_suffix(".json"), {**meta, "tensor_sha256": sha(path)})


def load_visual_cache(path, expected=None):
    meta = json.loads(path.with_suffix(".json").read_text())
    if expected and any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Cache identity changed")
    if sha(path) != meta["tensor_sha256"]:
        raise ValueError("Damaged cache")
    cache = load_file(path)
    validate_cache(cache, meta)
    return cache, meta
