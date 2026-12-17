import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

from .temporal import E2, P
from .plots import COLORS, save
from .stats import bootstrap


def report(df):
    out = E2 / "metrics"
    cols = [
        "ssim",
        "mae",
        "K_cosine_mean",
        "V_cosine_mean",
        "K_relative_l2_mean",
        "V_relative_l2_mean",
        "layer_token_ratio",
        "whole_token_ratio",
    ]
    df = df.copy()
    df["group"] = [f"d{int(d)}" if c == "temporal" else c for c, d in zip(df.condition, df.delta)]
    grouped = df.groupby(["sequence_id", "group"])
    seq = grouped[cols].mean()
    seq["median_candidates"] = grouped.layer_token_ratio.median()
    seq["count"] = grouped.size()
    seq.to_csv(out / "sequence_summary.csv")
    curves = []
    for group, v in seq.groupby(level="group"):
        for metric in cols:
            mean, low, high = bootstrap(v[metric])
            curves.append(dict(group=group, metric=metric, mean=mean, low=low, high=high))
    curves = pd.DataFrame(curves)
    curves.to_csv(out / "sequence_bootstrap.csv", index=False)
    t = df[df.condition == "temporal"].copy()
    t["ssim_bin"] = pd.cut(t.ssim, [-1, 0.8, 0.9, 0.95, 0.98, 0.99, 1], include_lowest=True)
    t.groupby(["sequence_id", "ssim_bin"], observed=True)[cols].agg(
        ["count", "mean", "std", "min", "max"]
    ).to_csv(out / "ssim_bins.csv")
    corr = []
    for scene, s in t.groupby("sequence_id"):
        for x, y in [
            ("ssim", "K_cosine_mean"),
            ("ssim", "V_cosine_mean"),
            ("mae", "K_relative_l2_mean"),
            ("mae", "V_relative_l2_mean"),
            ("delta", "layer_token_ratio"),
        ]:
            corr.append(
                dict(
                    sequence=scene,
                    x=x,
                    y=y,
                    spearman=spearmanr(s[x], s[y]).statistic,
                    pearson=pearsonr(s[x], s[y]).statistic,
                )
            )
    pd.DataFrame(corr).to_csv(out / "correlations.csv", index=False)
    d = P["deltas"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, keys, title in zip(
        axs.flat,
        [["ssim"], cols[2:4], cols[4:6], cols[6:]],
        ["Image SSIM", "Mean cosine", "Mean relative L2", "Joint candidate fraction"],
    ):
        for color, k in zip(COLORS, keys):
            tmp = curves[curves.metric == k].set_index("group").loc[[f"d{i}" for i in d]]
            ax.plot(d, tmp["mean"], "o-", color=color, label=k.split("_")[0] if k[0] in "KV" else k)
            ax.fill_between(d, tmp.low, tmp.high, color=color, alpha=0.14)
        ax.set(title=title, xticks=d, xlabel="Original frame interval")
        ax.legend()
    save(
        fig,
        E2,
        "temporal",
        "Effect of temporal separation",
        "6 scenes, 1,014 pairs   •   equal scene weights, 95% cluster bootstrap CI",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, k in zip(axes, "KV"):
        for color, g in zip(COLORS, ["d1", "d16", "far", "cross"]):
            v = np.sort(df[df.group == g][k + "_relative_l2_mean"])
            ax.step(v, np.arange(1, len(v) + 1) / len(v), color=color, label=g)
        ax.set(title=k, xlabel="Mean relative L2", ylabel="Cumulative fraction")
        ax.legend()
    save(
        fig,
        E2,
        "controls",
        "Adjacent, distant and cross-scene pairs",
        "6 scenes   •   d1 = 234, d16 = 144, far = 120, cross = 120 pairs",
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = list(P["sequences"])
    axes[0].boxplot(
        [t[(t.sequence_id == s) & (t.delta == 1)].layer_token_ratio for s in names],
        tick_labels=names,
    )
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set(title="Adjacent frames", ylabel="Layer-token candidate fraction")
    for s, color in zip(names, COLORS):
        vals = t[t.sequence_id == s]
        axes[1].scatter(vals.ssim, vals.V_relative_l2_mean, s=8, label=s, color=color, alpha=0.65)
    axes[1].legend(fontsize=8)
    axes[1].set(xlabel="SSIM", ylabel="V relative L2", title="All five intervals")
    save(
        fig,
        E2,
        "scenes",
        "Variation across fixed-camera scenes",
        "6 scenes   •   39 adjacent and 169 total temporal pairs per scene",
    )
    result = seq.groupby(level="group")[cols].mean()
    lines = [
        "# E2 固定机位序列的视觉缓存变化",
        "",
        "数据来自 [CDnet 2014](https://changedetection.net/dataset2014) 的 baseline 和 shadow 类。各序列取标注时间范围中间连续 40 帧，间隔按原始帧号计。仅依据帧号，不推算秒数。"
        "每帧独立推理，240 份缓存形成 1,014 个时间帧对。另有同帧自比较 240 对、同场景跨度至少 24 帧的远帧 120 对和跨场景 120 对。同帧只检查统计计算，独立重复性见 E0。",
        "",
        "主表按序列等权平均。候选要求每个 K/V head 余弦 ≥ 0.99 且相对 L2 ≤ 0.10。整 Token 需同时通过全部层。仅计两帧均无填充的完整网格。",
        "",
        "|间隔或对照|SSIM|K 余弦|V 余弦|K 相对 L2|V 相对 L2|层与 Token 组合|整 Token|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ["same", "d1", "d2", "d4", "d8", "d16", "far", "cross"]:
        r = result.loc[g]
        lines.append(
            f"|{g}|{r.ssim:.4f}|{r.K_cosine_mean:.4f}|{r.V_cosine_mean:.4f}|{r.K_relative_l2_mean:.4f}|{r.V_relative_l2_mean:.4f}|{r.layer_token_ratio:.2%}|{r.whole_token_ratio:.2%}|"
        )
    near = seq.xs("d1", level="group")
    far = seq.xs("cross", level="group")
    diffs = []
    for key in cols[4:]:
        m, l, h = bootstrap(near[key] - far[key])
        diffs.append(dict(metric=key, mean=m, low=l, high=h))
    pd.DataFrame(diffs).to_csv(out / "adjacent_minus_cross.csv", index=False)
    lines += [
        "",
        "## 相邻帧的场景差异",
        "",
        "|序列|平均 SSIM|K 误差|V 误差|候选组合比例中位数|",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in near.iterrows():
        lines.append(
            f"|{name}|{r.ssim:.4f}|{r.K_relative_l2_mean:.4f}|{r.V_relative_l2_mean:.4f}|{r.median_candidates:.2%}|"
        )
    c = curves[(curves.group == "d1") & (curves.metric == "layer_token_ratio")].iloc[0]
    lines += [
        "",
        f"相邻帧的平均候选比例为 {c['mean']:.2%}，按 6 段序列重采样 1,000 次的 95% 区间为 [{c.low:.2%}, {c.high:.2%}]。"
        f"其中 {int((near.median_candidates>=.5).sum())}/6 段的中位数达到 50%。相邻帧的 K、V 误差均低于跨场景对照的序列有 {int(((near.K_relative_l2_mean<far.K_relative_l2_mean)&(near.V_relative_l2_mean<far.V_relative_l2_mean)).sum())}/6 段。",
        "每段只有一个短窗口。重叠帧对共享图像，区间只概括这些场景间的波动。相邻帧少量物体变化、原视频编码和真实静止画面均可能影响缓存。",
        "",
        "![间隔曲线](figures/temporal.png)",
        "",
        "![误差分布](figures/controls.png)",
        "",
        "![场景差异](figures/scenes.png)",
        "",
        "数据引用：Wang 等，CDnet 2014: An Expanded Change Detection Benchmark Dataset，CVPR Workshops 2014。另见 [数据与校验值](manifests/sources.json)。",
    ]
    (E2 / "report.md").write_text("\n".join(lines) + "\n")
