import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .config import CFG


def bootstrap(array):
    x = np.array(array, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(CFG["seed"])
    reps = rng.choice(x, size=(CFG["bootstrap"], len(x)), replace=True).mean(axis=1)
    return x.mean(), *np.quantile(reps, [0.025, 0.975])


def pair_data(folder):
    data = pd.read_csv(folder / "kv_pair_metrics.csv")
    images = pd.read_csv(folder / "image_metrics.csv")
    return data[data.scope == "valid"].merge(
        images, on=["pair_id", "background", "condition", "level"], validate="many_to_one"
    )


def analyze(folder):
    df = pair_data(folder)
    rows, corr = [], []
    for keys, group in df.groupby(["condition", "level", "kv_type"]):
        for metric in [
            "cosine_mean",
            "relative_l2_mean",
            "layer_token_ratio",
            "whole_token_ratio",
            "ssim",
            "mae",
        ]:
            units = group.groupby("background")[metric].mean()
            mean, lo, hi = bootstrap(units)
            rows.append(
                dict(
                    condition=keys[0],
                    level=keys[1],
                    kv_type=keys[2],
                    metric=metric,
                    n=len(units),
                    mean=mean,
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(rows).to_csv(folder / "bootstrap_summary.csv", index=False)
    parts = []
    for (c, kind, bg), group in df[df.condition.isin(list("ABCD"))].groupby(
        ["condition", "kv_type", "background"]
    ):
        group = group.assign(strength=(group.level - 1).abs().round(3) if c == "C" else group.level)
        for x, y in [
            ("ssim", "cosine_mean"),
            ("mae", "relative_l2_mean"),
            ("strength", "relative_l2_mean"),
            ("strength", "layer_token_ratio"),
            ("changed_ratio_10", "relative_l2_mean"),
        ]:
            varying = group[x].nunique() > 1 and group[y].nunique() > 1
            parts.append(
                dict(
                    condition=c,
                    kv_type=kind,
                    background=bg,
                    x=x,
                    y=y,
                    spearman=spearmanr(group[x], group[y]).statistic if varying else np.nan,
                    pearson=pearsonr(group[x], group[y]).statistic if varying else np.nan,
                )
            )
    parts = pd.DataFrame(parts)
    parts.to_csv(folder / "correlation_by_background.csv", index=False)
    for keys, group in parts.groupby(["condition", "kv_type", "x", "y"]):
        for method in ("spearman", "pearson"):
            mean, lo, hi = bootstrap(group[method])
            corr.append(
                dict(
                    condition=keys[0],
                    kv_type=keys[1],
                    x=keys[2],
                    y=keys[3],
                    method=method,
                    n=group[method].count(),
                    mean=mean,
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(corr).to_csv(folder / "correlation_summary.csv", index=False)
