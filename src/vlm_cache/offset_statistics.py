"""Source-level paired inference. Pair weights retain shared-source dependence."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .context_data import CTX
from .offset_metrics import recovery


def rho(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def counts(n):
    return np.random.default_rng(CTX["seed"]).multinomial(
        n, np.full(n, 1 / n), size=CTX["bootstrap"]
    )


def interval(values):
    valid = np.asarray(values)
    valid = valid[np.isfinite(valid)]
    return list(np.quantile(valid, [0.025, 0.975])) if len(valid) else [np.nan] * 2


def results_row(metric, group, kind, estimate, draws, n, nctx, **extra):
    low, high = interval(draws)
    return dict(
        metric=metric,
        group=group,
        K_or_V=kind,
        estimate=estimate,
        CI_low=low,
        CI_high=high,
        source_count=n,
        context_count=nctx,
        bootstrap_valid=int(np.isfinite(draws).sum()),
        **extra,
    )


def weighted_ranks(values, weights):
    # Tied ranks of the expanded bootstrap sample, without expanding pairs.
    _, idx = np.unique(values, return_inverse=True)
    summed = np.zeros((len(weights), idx.max() + 1), float)
    for i, col in enumerate(idx):
        summed[:, col] += weights[:, i]
    return (np.cumsum(summed, axis=1) - 0.5 * summed)[:, idx]


def pair_rho(g):
    frame = g.pivot(
        index=["source_a", "source_b"], columns="context_dst", values="offset_dist"
    )
    x = (
        g.groupby(["source_a", "source_b"])
        .visual_distance.first()
        .reindex(frame.index)
        .to_numpy()
    )
    sources, inv = np.unique(
        np.array(frame.index.tolist()).flatten(), return_inverse=True
    )
    w = counts(len(sources))
    w = w[:, inv[::2]] * w[:, inv[1::2]]
    w = np.vstack([np.ones(len(x)), w])

    def std(z):
        ranks = weighted_ranks(z, w)
        centered = ranks - (ranks * w).sum(1, keepdims=True) / np.maximum(
            w.sum(1, keepdims=True), 1
        )
        scale = np.sqrt((centered**2 * w).sum(1, keepdims=True))
        return centered / np.where(scale > 0, scale, np.nan)

    a = std(x)
    vals = np.array([(a * std(v) * w).sum(1) for v in frame.to_numpy().T])
    stats = pd.DataFrame(vals).median().to_numpy()
    return stats[0], stats[1:], len(sources), vals[:, 0]


def matched_effects(g):
    d = g[g.relation.isin(["opposite", "same"])].copy()
    d["bin"] = np.floor(d.lexical_sim / CTX["jaccard_width"]).astype(int)
    keys = ["source_id", "axis", "bin"]
    x = (
        d.groupby(keys + ["relation"])
        .offset_dist.mean()
        .unstack()
        .reindex(columns=["opposite", "same"])
        .dropna()
    )
    result = (x.opposite - x.same).rename("effect").reset_index()
    return result


def geometry(c1, c2):
    out = []
    for kind, g in c1.groupby("K_or_V"):
        v, draws, n, per_context = pair_rho(g)
        out.append(
            results_row(
                "rho",
                "image",
                kind,
                v,
                draws,
                n,
                len(per_context),
                mean=np.mean(per_context),
                median=v,
            )
        )
    for (kind, ref), g in c2.groupby(["K_or_V", "reference"]):
        matched = matched_effects(g)
        for axis in [0, *sorted(g.axis.unique()[g.axis.unique() != 0])]:
            x = matched if axis == 0 else matched[matched.axis == axis]
            v = (
                x.groupby(["source_id", "axis"])
                .effect.mean()
                .groupby(level=0)
                .mean()
                .to_numpy()
            )
            draws = counts(len(v)) @ v / len(v) if len(v) else []
            out.append(
                results_row(
                    "semantic_effect",
                    ref,
                    kind,
                    np.mean(v) if len(v) else np.nan,
                    draws,
                    len(v),
                    g.context_a.nunique() + 1,
                    axis=axis,
                    matched_cells=len(x),
                    median=np.median(v) if len(v) else np.nan,
                )
            )
    return out


def performance(pred):
    # NN hyperparameters and comparator are chosen on validation sources only.
    out = []
    for (exp, fold, kind), g in pred.groupby(["experiment", "fold", "K_or_V"]):
        val = (
            g[g.split == "val"]
            .groupby(["method", "k", "tau"])[["error_sq", "truth_sq"]]
            .sum()
        )
        val["gain"] = 1 - val.error_sq / val.truth_sq.replace(0, np.nan)
        scores = val.groupby(level=0).gain.max().to_dict()

        def best(methods):
            return max(
                methods,
                key=lambda s: (
                    scores[s] if np.isfinite(scores.get(s, np.nan)) else -np.inf
                ),
            )

        method = (
            best(["Image-NN", "Token-NN"])
            if exp in ("image", "direct")
            else "Semantic-NN"
        )
        baseline = (
            "Mean"
            if exp in ("image", "direct")
            else best(["Mean", "Zero", "Lexical-NN"])
        )
        test = g[g.split == "test"]
        # Three random seeds are summarized together with a per-seed breakdown.
        for name, rows in test.groupby("method"):
            d = rows.groupby("source_id")[["error_sq", "truth_sq"]].sum()
            w = counts(len(d))
            num, den = d.sum()
            ds = w @ d.truth_sq.to_numpy()
            draws = 1 - (w @ d.error_sq.to_numpy()) / np.where(ds == 0, np.nan, ds)
            out.append(
                results_row(
                    "G",
                    exp,
                    kind,
                    recovery(num, den),
                    draws,
                    len(d),
                    rows.target_context.nunique(),
                    fold=fold,
                    method=name,
                    cache_error=rows.cache_error.mean(),
                    offset_error=rows.offset_error.mean(),
                    writeback_error=rows.writeback_error.mean(),
                    coverage=rows.coverage.mean(),
                    fallback=rows.fallback.sum(),
                    k=rows.k.iloc[0],
                    tau=rows.tau.iloc[0],
                )
            )
        x = (
            test[test.method == method]
            .groupby("source_id")[["error_sq", "truth_sq"]]
            .sum()
        )
        y = (
            test[test.method == baseline]
            .groupby("source_id")[["error_sq", "truth_sq"]]
            .sum()
        )
        if not x.truth_sq.equals(y.truth_sq):
            raise ValueError("Unpaired comparison")
        change = y.error_sq - x.error_sq
        w = counts(len(x))
        den = w @ x.truth_sq.to_numpy()
        draws = (w @ change.to_numpy()) / np.where(den == 0, np.nan, den)
        value = change.sum() / x.truth_sq.sum() if x.truth_sq.sum() > 0 else np.nan
        out.append(
            results_row(
                "gain",
                exp,
                kind,
                value,
                draws,
                len(x),
                test.target_context.nunique(),
                fold=fold,
                method=method,
                baseline=baseline,
            )
        )
    return out
