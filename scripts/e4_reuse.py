"""Offline visual KV replacement, re-running the entire post-image suffix for every mask."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from transformers import DynamicCache

from vlm_cache.config import CFG, sha
from vlm_cache.cache import layers_of
from vlm_cache.modeling import load_model, prepare_inputs
from vlm_cache.temporal import E4, P, prerequisites
from vlm_cache.vqa import reuse_mask


def full(model, inputs):
    idx = (inputs.input_ids[0] == model.config.image_token_id).nonzero().flatten()
    p = idx[-1].item() + 1
    assert (
        idx.numel() == 256
        and (idx.diff() == 1).all()
        and inputs.input_ids[0, p] == model.config.vision_end_token_id
    )
    pos, _ = model.model.get_rope_index(
        input_ids=inputs.input_ids,
        image_grid_thw=inputs.image_grid_thw,
        attention_mask=inputs.attention_mask,
    )
    out = model(**inputs, position_ids=pos, use_cache=True, return_dict=True)
    layers = layers_of(out.past_key_values)
    # [K/V, layer, head, prefix token, head dim]
    prefix = torch.stack([torch.stack([layer[j][0, :, :p, :] for layer in layers]) for j in (0, 1)])
    assert prefix.shape == (2, 36, 2, p, 128)
    return prefix, out.logits[0, -1].float(), pos


def suffix(model, inputs, pos, cur, old, mask):
    p = cur.size(-2)
    n = inputs.input_ids.shape[1]
    mix = cur.clone()
    mix[:, :, :, -256:, :] = torch.where(
        mask[None, :, None, :, None], old[:, :, :, -256:, :], cur[:, :, :, -256:, :]
    )
    prefix = DynamicCache()
    for layer in range(mix.shape[1]):
        prefix.update(mix[0, layer].unsqueeze(0), mix[1, layer].unsqueeze(0), layer)
    assert prefix.get_seq_length() == p
    out = model(
        input_ids=inputs.input_ids[:, p:],
        attention_mask=inputs.attention_mask,
        position_ids=pos[..., p:],
        cache_position=torch.arange(p, n, device=cur.device),
        past_key_values=prefix,
        use_cache=True,
        return_dict=True,
    )
    assert out.past_key_values.get_seq_length() == n
    return out.logits[0, -1].float()


def compare_logits(base, alt):
    lp = base.log_softmax(-1)
    kl = (lp.exp() * (lp - alt.log_softmax(-1))).sum()
    return float(kl.clamp_min(0)), float((base - alt).norm() / base.norm())


def scores(a, b, old, cur):
    diff = np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) / 255
    pixel = diff.reshape(16, 28, 16, 28, 3).mean((1, 3, 4)).flatten()
    x, y = old[:, :, :, -256:].float(), cur[:, :, :, -256:].float()
    error = ((x - y).norm(dim=-1) / (y.norm(dim=-1) + 1e-8)).amax((0, 2)).cpu().numpy()
    return {"pixel": np.broadcast_to(pixel, error.shape), "oracle": error, "random": error}


@torch.inference_mode()
def main():
    prerequisites("e0", "full")
    manifest = E4 / "manifests/questions.csv"
    assert sha(manifest) == json.loads((E4 / "manifests/frozen.json").read_text())["sha256"]
    model, proc = load_model()
    opts = [proc.tokenizer.encode(answer, add_special_tokens=False) for answer in "AB"]
    assert all(len(x) == 1 for x in opts) and opts[0] != opts[1]
    opts = [x[0] for x in opts]
    records = []
    gates = []
    saved = []
    dest = E4 / "metrics"
    dest.mkdir(exist_ok=True)

    def answer(logits):
        return "AB"[int(logits[opts].argmax())]

    for q in pd.read_csv(manifest).itertuples():
        assert sha(Path(q.image_a)) == q.hash_a and sha(Path(q.image_b)) == q.hash_b
        a, b = Image.open(q.image_a), Image.open(q.image_b)
        prev, cur = [
            prepare_inputs(image, proc, dict(CFG, question=q.question)) for image in (a, b)
        ]
        for key in ("input_ids", "attention_mask", "image_grid_thw"):
            assert torch.equal(prev[key], cur[key])
        old, history, old_pos = full(model, prev)
        new, base, pos = full(model, cur)
        assert torch.equal(old_pos, pos) and torch.equal(old[:, :, :, :-256], new[:, :, :, :-256])
        empty = torch.zeros((36, 256), dtype=torch.bool, device="cuda")
        exact = suffix(model, cur, pos, new, old, empty)
        kl, rel = compare_logits(base, exact)
        gates.append(
            dict(
                question_id=q.question_id,
                full=answer(base),
                exact=answer(exact),
                kl=kl,
                relative_l2=rel,
                max_abs=float((base - exact).abs().max()),
                prefix=new.shape[-2],
                suffix=cur.input_ids.shape[1] - new.shape[-2],
            )
        )
        saved.append(
            (
                q,
                dict(input_ids=cur.input_ids, attention_mask=cur.attention_mask),
                pos,
                old.cpu(),
                new.cpu(),
                base,
                history,
                exact,
                scores(a, b, old, new),
            )
        )
        if len(saved) % 8 == 0:
            print("Exact split", len(saved), flush=True)
    gate = pd.DataFrame(gates)
    gate.to_csv(dest / "exact_split.csv", index=False)
    print("Split checks", gate.kl.max(), gate.relative_l2.max(), (gate.full == gate.exact).mean())
    if not (
        (gate.full == gate.exact)
        & (gate.kl <= P["split_max_kl"])
        & (gate.relative_l2 <= P["split_max_relative_l2"])
    ).all():
        raise ValueError("Full and Exact Split disagree. Stop before approximate reuse.")
    from types import SimpleNamespace

    for i, (q, inputs, pos, old_cpu, new_cpu, base, history, exact, score) in enumerate(saved):
        cur = SimpleNamespace(**inputs)
        old, new = old_cpu.cuda(), new_cpu.cuda()

        def add(logits, method, unit="uniform", target=0, actual=0, seed=-1):
            prediction = answer(logits)
            kl, rel = compare_logits(base, logits)
            prob = logits[opts].softmax(-1)
            records.append(
                dict(
                    pair_id=q.question_id,
                    question_id=q.question_id,
                    background=q.background,
                    event=q.event,
                    changed_event=q.changed_event,
                    history_answer=q.history_answer,
                    history_pred=answer(history),
                    gt_answer=q.gt_answer,
                    full_answer=answer(base),
                    method=method,
                    unit=unit,
                    ratio_target=target,
                    ratio_actual=actual,
                    seed=seed,
                    reuse_answer=prediction,
                    correct=prediction == q.gt_answer,
                    agreement=prediction == answer(base),
                    stale_answer=prediction == q.history_answer,
                    kl=kl,
                    logit_relative_l2=rel,
                    p_A=float(prob[0]),
                    p_B=float(prob[1]),
                    delta_p_A=float(prob[0] - base[opts].softmax(-1)[0]),
                )
            )

        add(base, "full")
        add(exact, "exact")
        stale = suffix(model, cur, pos, new, old, ~empty)
        if (
            answer(stale) != answer(history)
            or compare_logits(history, stale)[0] > P["split_max_kl"]
        ):
            raise ValueError(f"Stale control mismatch {q.question_id}")
        add(stale, "stale", target=1, actual=1)
        for unit in ("token", "layer_token"):
            for method, values in score.items():
                for seed in P["mask_seeds"] if method == "random" else [None]:
                    for r in P["reuse"][1:-1]:
                        mask = reuse_mask(values, r, unit, seed)
                        logits = suffix(model, cur, pos, new, old, torch.from_numpy(mask).cuda())
                        add(logits, method, unit, r, mask.mean(), seed if seed is not None else -1)
        if (i + 1) % 4 == 0:
            print("VQA", i + 1, "/", len(saved))
            pd.DataFrame(records).to_csv(dest / "reuse_metrics.csv", index=False)
    np.savez_compressed(
        E4 / "error_maps.npz", **{item[0].question_id: item[-1]["oracle"].mean(0) for item in saved}
    )


if __name__ == "__main__":
    main()
