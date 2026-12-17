import os
from time import perf_counter

import torch

from .cache import layers_of, validate_cache
from .config import CFG, MODEL, fingerprint


def load_model(config=CFG):
    if "GPU_INDEX" not in os.environ or torch.cuda.device_count() != 1:
        raise RuntimeError("Use scripts/check_gpu.py to select a single idle GPU")
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if (MODEL / "revision").read_text().strip() != config["revision"]:
        raise ValueError("Model revision mismatch")
    torch.manual_seed(config["seed"])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proc = AutoProcessor.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL,
            torch_dtype=dtype,
            attn_implementation=config["attention"],
            local_files_only=True,
            use_safetensors=True,
        )
        .to("cuda")
        .eval()
    )
    model.study_fingerprint = fingerprint()
    return model, proc


def prepare_inputs(image, processor, config=CFG):
    if image.size != (config["size"],) * 2 or image.mode != "RGB":
        raise ValueError("Expect preprocessed square RGB")
    messages = [
        dict(role="system", content=config["system"]),
        dict(
            role="user",
            content=[dict(type="image", image=image), dict(type="text", text=config["question"])],
        ),
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[image], padding=False, return_tensors="pt").to("cuda")


@torch.inference_mode()
def extract_visual_kv(model, inputs):
    conf = model.config
    text = getattr(conf, "text_config", conf)
    vis = conf.vision_config
    idx = (inputs.input_ids[0] == conf.image_token_id).nonzero().flatten()
    pos, delta = model.model.get_rope_index(
        input_ids=inputs.input_ids,
        image_grid_thw=inputs.image_grid_thw,
        attention_mask=inputs.attention_mask,
    )
    t, h, w = inputs.image_grid_thw[0].tolist()
    rows, cols = h // vis.spatial_merge_size, w // vis.spatial_merge_size
    n, seq = idx.numel(), inputs.input_ids.size(1)
    expected = (
        text.num_hidden_layers,
        text.num_key_value_heads,
        n,
        text.hidden_size // text.num_attention_heads,
    )
    if (
        expected != (36, 2, 256, 128)
        or (t, rows, cols) != (1, 16, 16)
        or (idx.diff() != 1).any()
        or h * vis.patch_size != CFG["size"]
    ):
        raise ValueError(f"Unexpected model layout {expected}, {t,h,w}")
    coords = pos[:, 0, idx].cpu()
    if not torch.equal(
        coords - coords[:, :1],
        torch.stack(
            [torch.zeros(n, dtype=torch.long), torch.arange(n) // cols, torch.arange(n) % cols]
        ),
    ):
        raise ValueError("mRoPE positions do not follow the image grid")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    out = model(**inputs, position_ids=pos, use_cache=True, return_dict=True)
    torch.cuda.synchronize()
    prefill = perf_counter() - start
    layers = layers_of(out.past_key_values)
    if len(layers) != expected[0]:
        raise ValueError("Incomplete cache")
    for k, v in layers:
        if k.shape != v.shape or tuple(k.shape) != (1, expected[1], seq, expected[-1]):
            raise ValueError(f"Invalid layer shape {k.shape} {v.shape}")
    tick = perf_counter()
    cache = {
        name: torch.stack([pair[i][0].index_select(1, idx) for pair in layers]).cpu()
        for i, name in enumerate(("K", "V"))
    }
    transfer = perf_counter() - tick
    peak = torch.cuda.max_memory_allocated() / 2**20
    logits, token_ids = out.logits[0, -1].float().topk(5)
    meta = dict(
        input_ids=inputs.input_ids.tolist(),
        attention_mask=inputs.attention_mask.tolist(),
        visual_idx=idx.tolist(),
        position_ids=pos.tolist(),
        rope_delta=delta.tolist(),
        image_grid_thw=inputs.image_grid_thw.tolist(),
        grid=[rows, cols],
        pre_text=[0, idx[0].item()],
        post_text=[idx[-1].item() + 1, seq],
        layer_shapes=[list(k.shape) for k, _ in layers],
        dtype=str(cache["K"].dtype),
        shape=list(expected),
        fingerprint=model.study_fingerprint,
        top5_ids=token_ids.tolist(),
        top5_logits=logits.tolist(),
        prefill_ms=prefill * 1000,
        transfer_ms=transfer * 1000,
        peak_mib=peak,
    )
    validate_cache(cache, meta)
    return cache, meta
