"""Bounded-memory, same-position analyses. One image or one transfer at a time."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from skimage.metrics import structural_similarity

from .context_cache import cohort, embedding_path, mask, path_for, require
from .context_data import CTX, MAN, ROOT
from .context_prompts import jaccard, relation
from .offset_metrics import EPS, compare, energies


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=EPS)


class Study:
    def __init__(self, stage):
        require(stage, "collected")
        self.stage = stage
        self.folder = ROOT / stage / "metrics"
        self.noise = {
            k: np.array(v, np.float32) for k, v in require("c0")["noise"].items()
        }
        self.frames, self.contexts = cohort(stage)
        self.tasks = [c for c, r in self.contexts.items() if r["intent"]]
        self.natural = [i for i, r in self.frames.items() if r["transform"] == "base"]
        self.masks = {i: mask(r) for i, r in self.frames.items()}
        self.emb, self.pooled = {}, {}
        for i in self.frames:
            a = load_file(embedding_path(stage, i))["embedding"].float().numpy()
            self.pooled[i] = unit(a[self.masks[i]].mean(0))
            self.emb[i] = unit(a)
        records = map(json.loads, (MAN / "contexts.jsonl").read_text().splitlines())
        self.semantic = {
            r["context_id"]: v
            for r, v in zip(records, np.load(MAN / "semantic.npy"), strict=True)
        }

    def read(self, i, c, kind, stage=None):
        with safe_open(path_for(stage or self.stage, i, c), framework="pt") as f:
            return f.get_tensor(kind).float().numpy()

    def delta(self, i, s, t, kind, stage=None):
        return self.read(i, t, kind, stage) - self.read(i, s, kind, stage)


def average(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def summarize(parts, idx, metadata):
    # layer=-1 denotes all layers. Separate vector means from flattened norms.
    x = {k: v[:, :, idx] for k, v in parts.items()}
    if not idx.any():
        return
    n = x["aa"].shape[0]
    agg = {k: v.mean((1, 2)) for k, v in x.items() if k != "offset_cos"}
    cos = x["offset_cos"]
    by_head = x["offset_dist"].mean(-1)
    for l in [-1, *range(n)]:

        def val(k):
            return float(agg[k].mean() if l == -1 else agg[k][l])

        aa, bb, err = val("aa"), val("bb"), val("error_sq")
        cs = cos if l == -1 else cos[l]
        dim_count = cs.size
        yield dict(
            **metadata,
            layer=l,
            **{
                f"dist_head_{h}": float(
                    by_head[:, h].mean() if l == -1 else by_head[l, h]
                )
                for h in range(by_head.shape[1])
            },
            offset_cos=average(cs),
            offset_dist=val("offset_dist"),
            norm_ratio=val("norm_ratio"),
            valid_count=int(idx.sum()),
            near_zero_fraction=float(np.isnan(cs).mean()),
            frobenius_dist=np.sqrt(err) / (np.sqrt(0.5 * (aa + bb)) + EPS),
            absolute_norm=np.sqrt(err * dim_count),
            absolute_rms=np.sqrt(err / 128),
            frobenius_cos=val("ab") / np.sqrt(aa * bb)
            if aa * bb > 0 and np.isfinite(cs).any()
            else np.nan,
        )


def norm_rows(i, r, s, t, kind, a, target, m, floor):
    e = energies(a)
    b = energies(target)
    for scope, idx in (("valid", m), ("all", np.ones_like(m))):
        x = e[:, :, idx]
        y = b[:, :, idx]
        rms = np.sqrt(x / a.shape[-1])
        near = (rms < floor[:, :, None]).sum(-1)
        for l, h in np.ndindex(floor.shape):
            norm = np.sqrt(x[l, h].sum())
            yield dict(
                image_id=i,
                source_id=r["source_id"],
                split=r["split"],
                transform=r["transform"],
                context_src=s,
                context_dst=t,
                K_or_V=kind,
                layer=l,
                head=h,
                scope=scope,
                rms=np.sqrt(x[l, h].mean() / a.shape[-1]),
                norm=norm,
                relative_norm=norm / (np.sqrt(y[l, h].sum()) + EPS),
                valid_count=int(idx.sum()),
                near_zero_count=near[l, h],
                coverage=1 - near[l, h] / idx.sum(),
            )


def c2(st):
    pairs, norms = [], []
    for i, r in st.frames.items():
        m = st.masks[i]
        for kind in ("K", "V"):
            for s in (
                ["P0", "P0_alt"]
                if r["split"] == "test" and i in st.natural and st.stage == "full"
                else ["P0"]
            ):
                src = st.read(i, s, kind)
                bank = {}
                for t in st.tasks:
                    target = st.read(i, t, kind)
                    bank[t] = target - src
                    norms.extend(
                        norm_rows(i, r, s, t, kind, bank[t], target, m, st.noise[kind])
                    )
                for a, b in combinations(st.tasks, 2):
                    ca, cb = st.contexts[a], st.contexts[b]
                    data = compare(bank[a], bank[b], st.noise[kind])
                    axis = ca["axis"] if ca["axis"] == cb["axis"] else 0
                    present = (
                        {1: r["people"], 2: r["vehicles"]}.get(axis)
                        if r["transform"] == "base"
                        else None
                    )
                    meta = dict(
                        image_id=i,
                        source_id=r["source_id"],
                        split=r["split"],
                        transform=r["transform"],
                        reference=s,
                        context_a=a,
                        context_b=b,
                        relation=relation(ca, cb),
                        lexical_sim=jaccard(ca, cb),
                        semantic_sim=float(st.semantic[a] @ st.semantic[b]),
                        K_or_V=kind,
                        axis=axis,
                        present=present,
                    )
                    pairs.extend(summarize(data, m, dict(**meta, scope="valid")))
                    pairs.append(
                        next(
                            summarize(data, np.ones_like(m), dict(**meta, scope="all"))
                        )
                    )
                del bank
        # Flush by image to avoid retaining millions of Python dictionaries.
        yield pd.DataFrame(pairs), pd.DataFrame(norms)
        pairs, norms = [], []


def visual_pairs(st):
    result = []
    for a, b in combinations(st.frames, 2):
        ra, rb = st.frames[a], st.frames[b]
        if ra["split"] != rb["split"]:
            continue
        same = ra["source_id"] == rb["source_id"]
        if (not same and (a not in st.natural or b not in st.natural)) or (
            same and a not in st.natural and b not in st.natural
        ):
            continue
        m = st.masks[a] & st.masks[b]
        if not m.any():
            raise ValueError("Empty paired mask")
        u, v = [
            np.asarray(Image.open(st.frames[k]["path"]).convert("L")) for k in (a, b)
        ]
        pix = m.reshape(16, 16).repeat(28, 0).repeat(28, 1)
        rgb = [
            np.asarray(Image.open(st.frames[k]["path"]), np.float32)[pix]
            for k in (a, b)
        ]
        ssim = structural_similarity(u, v, data_range=255, full=True)[1][pix].mean()
        result.append(
            dict(
                image_a=a,
                image_b=b,
                source_a=ra["source_id"],
                source_b=rb["source_id"],
                split=ra["split"],
                image_relation="A1" if same else "natural",
                visual_distance=float(
                    np.linalg.norm(st.emb[a][m] - st.emb[b][m], axis=-1).mean()
                ),
                pooled_cos=float(st.pooled[a] @ st.pooled[b]),
                ssim=float(ssim),
                rgb_mae=float(np.abs(rgb[0] - rgb[1]).mean() / 255),
            )
        )
    low, high = np.quantile(
        [
            x["pooled_cos"]
            for x in result
            if x["split"] == "train" and x["image_relation"] == "natural"
        ],
        [1 / 3, 2 / 3],
    )
    for r in result:
        if r["image_relation"] == "natural":
            r["image_relation"] = (
                "A2"
                if r["pooled_cos"] >= high
                else ("A3" if r["pooled_cos"] <= low else "middle")
            )
    return result


def matches(st, intent):
    rng = np.random.default_rng([CTX["seed"], intent])
    for i in st.natural:
        m = np.flatnonzero(st.masks[i])
        for u in rng.choice(m, min(CTX["samples_per_image"], len(m)), replace=False):
            candidates = [
                (float(np.linalg.norm(st.emb[i][u] - st.emb[j][u])), j)
                for j in st.natural
                if i != j
                and st.frames[i]["split"] == st.frames[j]["split"]
                and st.masks[j][u]
            ]
            candidates.sort()
            n = min(CTX["neighbors"], len(candidates))
            groups = [
                ("near", candidates[:n]),
                ("far", candidates[::-1][:n]),
                (
                    "random",
                    [
                        candidates[p]
                        for p in rng.choice(len(candidates), n, replace=False)
                    ],
                ),
            ]
            for label, pairs in groups:
                for dist, j in pairs:
                    yield dict(
                        query=i,
                        source_id=st.frames[i]["source_id"],
                        candidate=j,
                        position=int(u),
                        match_type=label,
                        visual_distance=dist,
                        distance_bin=min(19, int(dist * 10)),
                        split=st.frames[i]["split"],
                    )


def token_summary(st, t, kind, bank):
    df = pd.DataFrame(matches(st, st.contexts[t]["intent"]))
    if df.empty:
        raise ValueError("No usable token pairs")
    df["transfer_id"] = t
    df["K_or_V"] = kind
    folder = st.folder / "detail"
    folder.mkdir(exist_ok=True)
    if kind == "K":
        df.to_parquet(folder / f"matches_{t}.parquet", index=False)
    keys = ["transfer_id", "source_id", "match_type", "K_or_V", "distance_bin", "split"]
    outputs = []
    for l in range(st.noise[kind].shape[0]):

        def take(col):
            return np.stack([bank[i][l, :, u, :] for i, u in zip(df[col], df.position)])

        x, y = take("query"), take("candidate")
        df["offset_dist"] = (
            np.sqrt(energies(x - y))
            / (np.sqrt(0.5 * (energies(x) + energies(y))) + EPS)
        ).mean(-1)
        out = (
            df.groupby(keys)
            .offset_dist.agg(["count", "mean"])
            .reset_index()
            .rename(columns={"mean": "offset_dist_mean"})
        )
        out["layer"] = l
        outputs.append(out)
    return pd.concat(outputs, ignore_index=True)


def c1(st):
    visual = visual_pairs(st)
    pd.DataFrame(visual).to_csv(st.folder / "visual_pairs.csv", index=False)
    for kind in ("K", "V"):
        for t in st.tasks:
            bank = {i: st.delta(i, "P0", t, kind) for i in st.frames}
            step = 4 if st.stage == "full" else 2
            other = f"H{(int(t[1]) - 1 + 2) % (2 * step) + 1}.{t[-1]}"
            alternate = {i: st.delta(i, "P0", other, kind) for i in st.natural}
            pairs = []
            for meta in visual:
                a, b = meta["image_a"], meta["image_b"]
                if a == b:
                    continue
                valid = st.masks[a] & st.masks[b]
                for target in [t, other] if meta["image_relation"] != "A1" else [t]:
                    key = dict(
                        **meta,
                        context_src="P0",
                        context_dst=t,
                        other_dst=target,
                        K_or_V=kind,
                    )
                    if target != t:
                        key["image_relation"] = "A4"
                    data = compare(
                        bank[a],
                        bank[b] if target == t else alternate[b],
                        st.noise[kind],
                    )
                    pairs.extend(summarize(data, valid, dict(**key, scope="valid")))
                    pairs.append(
                        next(
                            summarize(
                                data, np.ones_like(valid), dict(**key, scope="all")
                            )
                        )
                    )
            if t == "H1.1":
                for i in st.natural:
                    if path_for("c0", i, t).exists():
                        data = compare(
                            bank[i], st.delta(i, "P0", t, kind, "c0"), st.noise[kind]
                        )
                        key = dict(
                            image_a=i,
                            image_b=i,
                            source_a=st.frames[i]["source_id"],
                            source_b=st.frames[i]["source_id"],
                            split=st.frames[i]["split"],
                            image_relation="A0",
                            visual_distance=0.0,
                            pooled_cos=1.0,
                            ssim=1.0,
                            rgb_mae=0.0,
                            context_src="P0",
                            context_dst=t,
                            other_dst=t,
                            K_or_V=kind,
                            scope="valid",
                        )
                        pairs.extend(summarize(data, st.masks[i], key))
            del alternate
            yield pd.DataFrame(pairs), token_summary(st, t, kind, bank)
            del bank


def analyze(st, which):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dest = st.folder / (which + "_pair_metrics.parquet")
    summary = st.folder / (
        "offset_norms.csv" if which == "c2" else "c1_token_summary.csv"
    )
    writer = None
    try:
        for i, (pairs, extra) in enumerate((c1 if which == "c1" else c2)(st)):
            if which == "c2":
                pairs["present"] = pairs.present.astype("boolean")
            block = pa.Table.from_pandas(pairs, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(dest.with_suffix(".part"), block.schema)
            writer.write_table(block)
            extra.to_csv(
                summary.with_suffix(".part"),
                mode="a" if i else "w",
                header=not i,
                index=False,
            )
            print(which, i + 1, len(pairs))
    finally:
        if writer:
            writer.close()
    dest.with_suffix(".part").replace(dest)
    summary.with_suffix(".part").replace(summary)
