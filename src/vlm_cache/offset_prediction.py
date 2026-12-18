"""Anchor selection has no access to target KV. Only the scorer opens targets."""

from itertools import product

import numpy as np
import pandas as pd

from .context_data import CTX
from .context_prompts import jaccard
from .offset_metrics import evaluate, recovery


def context_folds(records, split):
    axes = sorted({x["axis"] for x in records.values() if x["axis"]})
    versions = max(x["version"] for x in records.values())
    held = versions if split == "test" else max(2, versions - 1)
    for t, r in records.items():
        if r["version"] == held:
            yield (
                "rewrite",
                0,
                t,
                [k for k, v in records.items() if 0 < v["version"] < held],
            )
    for outer in axes:
        # Nested validation never uses any prompt of the outer axis.
        for axis in [outer] if split == "test" else [x for x in axes if x != outer]:
            known = [
                k
                for k, v in records.items()
                if v["axis"] and v["axis"] not in (axis, outer)
            ]
            if not known:  # two-axis smoke: no inner fold exists
                continue
            for t, r in records.items():
                if r["axis"] == axis:
                    yield "axis", outer, t, known


def weights(scores, valid, k, tau):
    # Rows are candidate anchors, columns are query positions.
    scores = np.broadcast_to(scores, valid.shape)
    if not valid.shape[0]:
        return np.zeros(valid.shape, np.float32)
    ranked = np.where(valid, scores, -np.inf)
    chosen = np.argsort(-ranked, axis=0, kind="stable")[:k]
    use = np.zeros_like(valid)
    np.put_along_axis(use, chosen, True, axis=0)
    use &= valid
    peak = np.where(use, scores, -np.inf).max(0)
    peak[~np.isfinite(peak)] = 0
    w = np.exp(np.where(use, (scores - peak) / tau, -np.inf)).astype(np.float32)
    return w / w.sum(0).clip(min=1e-12)


def blend(anchors, w, shape):
    pred = np.zeros(shape, np.float32)
    for a, r in zip(anchors, w, strict=True):
        if r.any():
            pred += a * r[None, None, :, None]
    return pred


def variants(valid, scores, intent, rng_key, selected):
    zeros = np.zeros(valid.shape, np.float32)
    yield "Zero", 0, 0, zeros
    yield "Mean", 0, 0, weights(zeros, valid, len(valid), 1)
    for seed in CTX["random_seeds"]:
        sim = np.random.default_rng([seed, *rng_key]).random((len(valid), 1))
        yield f"Random-{seed}", 1, 1, weights(sim, valid, 1, 1)
    if intent is not None:
        yield (
            "Intent-Oracle",
            0,
            0,
            weights(zeros, valid & intent[:, None], len(valid), 1),
        )
    for name, s in scores.items():
        grid = (
            product(CTX["k"], CTX["temperature"])
            if selected is None
            else [selected.get(name, (1, 0.05))]
        )
        for k, tau in grid:
            yield name, k, tau, weights(s, valid, k, tau)


def score(
    query, anchors, valid, scores, intent, source, read_target, selected, rng_key
):
    if any(a.shape != source.shape for a in anchors) or len(anchors) != len(valid):
        raise ValueError("Bad anchor layout")
    options = list(variants(valid, scores, intent, rng_key, selected))
    # All input selection and weights are locked before loading the target.
    truth = read_target()
    for name, k, tau, w in options + [("True", 0, 0, None)]:
        pred = truth - source if w is None else blend(anchors, w, source.shape)
        count = (w > 0).sum(0) if w is not None else np.ones(source.shape[-2], int)
        yield dict(
            **query,
            method=name,
            k=k,
            tau=tau,
            coverage=float((count > 0).mean()),
            fallback=int((count == 0).sum()),
            anchor_count=float(count.mean()),
            **evaluate(source, truth, pred),
        )


def select_parameters(rows):
    df = pd.DataFrame(rows)
    best = {}
    keys = ["experiment", "fold", "K_or_V", "method", "k", "tau"]
    for key, g in df.groupby(keys, sort=True):
        exp, fold, kind, name, k, tau = key
        if not name.endswith("-NN"):
            continue
        val = recovery(g.error_sq.sum(), g.truth_sq.sum())
        val = val if np.isfinite(val) else -np.inf
        choices = best.setdefault((exp, fold, kind), {})
        if name not in choices or val > choices[name][0]:
            choices[name] = (val, int(k), float(tau))
    return {key: {m: (k, t) for m, (_, k, t) in v.items()} for key, v in best.items()}


def predict(study, which):
    rows = []
    ids = study.natural
    train = [i for i in ids if study.frames[i]["split"] == "train"]
    for split in ("val", "test"):
        params = select_parameters(rows) if split == "test" else None
        test = [i for i in ids if study.frames[i]["split"] == split]
        for kind in ("K", "V"):

            def query(i, exp, fold, s, t):
                return dict(
                    experiment=exp,
                    split=split,
                    fold=fold,
                    image_id=i,
                    source_id=study.frames[i]["source_id"],
                    context_src=s,
                    target_context=t,
                    K_or_V=kind,
                )

            if which == "c1":
                if {study.frames[x]["source_id"] for x in train} & {
                    study.frames[x]["source_id"] for x in test
                }:
                    raise ValueError("Anchor leakage")
                for s, t in [("P0", t) for t in study.tasks] + [
                    tuple(p) for p in CTX["direct_transfers"]
                ]:
                    exp = "image" if s == "P0" else "direct"
                    bank = [study.delta(i, s, t, kind) for i in train]
                    for i in test:
                        m = study.masks[i]
                        anchors = [a[:, :, m, :] for a in bank]
                        valid = np.stack([study.masks[j][m] for j in train])
                        scores = {
                            "Image-NN": np.array(
                                [study.pooled[i] @ study.pooled[j] for j in train]
                            )[:, None],
                            "Token-NN": np.stack(
                                [
                                    (study.emb[i][m] * study.emb[j][m]).sum(-1)
                                    for j in train
                                ]
                            ),
                        }
                        selected = (
                            None if params is None else params.get((exp, 0, kind), {})
                        )
                        rows.extend(
                            score(
                                query(i, exp, 0, s, t),
                                anchors,
                                valid,
                                scores,
                                None,
                                study.read(i, s, kind)[:, :, m, :],
                                lambda: study.read(i, t, kind)[:, :, m, :],
                                selected,
                                [ids.index(i), study.tasks.index(t)],
                            )
                        )
                    del bank
            else:
                for i in test:
                    m = study.masks[i]
                    src = study.read(i, "P0", kind)[:, :, m, :]
                    for exp, fold, t, known in context_folds(study.contexts, split):
                        target = study.contexts[t]
                        if t in known or (
                            exp == "axis"
                            and any(study.contexts[a]["axis"] == fold for a in known)
                        ):
                            raise ValueError("Hidden prompt in anchors")
                        anchors = [
                            study.read(i, a, kind)[:, :, m, :] - src for a in known
                        ]
                        valid = np.ones((len(known), int(m.sum())), bool)
                        scores = {
                            "Lexical-NN": np.array(
                                [jaccard(target, study.contexts[a]) for a in known]
                            )[:, None],
                            "Semantic-NN": np.array(
                                [study.semantic[t] @ study.semantic[a] for a in known]
                            )[:, None],
                        }
                        intent = (
                            np.array(
                                [
                                    study.contexts[a]["intent"] == target["intent"]
                                    for a in known
                                ]
                            )
                            if exp == "rewrite"
                            else None
                        )
                        selected = (
                            None
                            if params is None
                            else params.get((exp, fold, kind), {})
                        )
                        rows.extend(
                            score(
                                query(i, exp, fold, "P0", t),
                                anchors,
                                valid,
                                scores,
                                intent,
                                src,
                                lambda: study.read(i, t, kind)[:, :, m, :],
                                selected,
                                [ids.index(i), study.tasks.index(t), fold],
                            )
                        )
            print("Prediction", which, kind, split, len(rows))
    return pd.DataFrame(rows)
