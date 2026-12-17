import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .temporal import E3, P
from .plots import COLORS, save
from .prediction import GLOBAL_EDGES, PATCH_EDGES


def macro(data, keys, values):
    scene = data.groupby(["dataset", "scene", *keys])[values].mean()
    return scene.groupby(["dataset", *keys]).mean().reset_index()


def report(pred, profile, examples):
    folder = E3 / "metrics"
    regions = pd.read_csv(folder / "regions.csv")
    distance = pd.read_csv(folder / "distance.csv")
    local = pd.read_csv(folder / "patch_correlation.csv")
    reg = macro(regions, ["condition", "mask_threshold", "region"], ["K", "V"])
    reg.to_csv(folder / "region_summary.csv", index=False)
    dist = macro(distance, ["condition", "distance"], ["K", "V"])
    dist.to_csv(folder / "distance_summary.csv", index=False)
    cor = macro(local, ["condition"], ["K", "V"])
    cor.to_csv(folder / "correlation_summary.csv", index=False)
    keys = ["method", "threshold", "update"]
    metrics = ["recall", "high_rate", "spearman", "pr_auc", "static_risk"]
    summary = macro(pred, keys, metrics)
    summary.to_csv(folder / "prediction_summary.csv", index=False)
    scene = pred.groupby(["dataset", "scene", *keys])[metrics].mean()
    scene.to_csv(folder / "prediction_by_scene.csv")
    pred.groupby(["dataset", *keys])[metrics].count().to_csv(folder / "defined_counts.csv")
    main = summary[summary.threshold == 0.10]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, name in zip(axes, ["E1", "E2"]):
        for color, method in zip(COLORS, ["random", "patch", "layer", "combined", "oracle"]):
            sub = main[(main.dataset == name) & (main.method == method)].sort_values("update")
            ax.plot(sub["update"], sub.recall, "o-", color=color, label=method)
        ax.set(
            title=name + " held-out scenes",
            xlabel="Fraction updated",
            ylabel="High-error recall",
            xticks=P["update"],
            ylim=(-0.02, 1.04),
        )
        ax.legend(fontsize=8)
    save(
        fig,
        E3,
        "prediction",
        "Where should the cache be updated?",
        "72 synthetic and 338 temporal pairs   •   mean by held-out scene   •   any head relative L2 > 0.10",
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for i, name in enumerate(["E1", "E2"]):
        for j, k in enumerate("KV"):
            ax = axes[i, j]
            for h, color in enumerate(COLORS[:2]):
                tmp = profile[
                    (profile.dataset == name) & (profile.kv_type == k) & (profile["head"] == h)
                ]
                ax.plot(tmp.layer, tmp.relative_l2, color=color, label=f"Head {h}")
            ax.set(title=f"{name} / {k}", xlabel="Layer", ylabel="Mean relative L2")
            ax.legend()
    save(
        fig,
        E3,
        "layers",
        "K and V sensitivity by layer and KV head",
        "216 E1 and 1,014 E2 pairs   •   valid grid cells, equal scene means",
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for i, name in enumerate(["E1", "E2"]):
        pair, maps = examples[name]
        for j, k in enumerate("KV"):
            ax = axes[i, j]
            im = ax.imshow(maps[j], cmap="magma", aspect="auto", vmin=0, vmax=np.nanmax(maps))
            ax.set(title=f"{k} / {pair}", xlabel="Visual token in raster order", ylabel="Layer")
            fig.colorbar(im, ax=ax)
    save(
        fig,
        E3,
        "maps",
        "Layer-by-token relative error",
        "One pair per dataset   •   mean across heads, same scale within a pair   •   padding excluded",
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, (c, title) in zip(
        axes, [("A", "Occlusion"), ("B", "Object shift"), ("temporal", "CDnet")]
    ):
        subset = dist[dist.condition == c]
        for k, color in zip("KV", COLORS):
            ax.plot(subset.distance, subset[k], "o-", color=color, label=k)
        ax.set(title=title, xlabel="Grid distance from change", ylabel="Relative L2")
        ax.legend()
    save(
        fig,
        E3,
        "distance",
        "Error beyond visibly changed cells",
        "E1 A/B and E2   •   floor of Euclidean distance   •   scene means conditional on available cells",
    )
    lines = [
        "# E3 视觉变化能否预测缓存误差",
        "",
        "只读取 E1、E2 的真实缓存统计。描述性分析包含 216 对受控变化与 1,014 对时间帧，排除同图、跨场景和远帧对照。仅使用不含填充的有效网格。",
        "",
        "## 测试集更新策略",
        "",
        f"E1 的测试背景为 {P['e1_test']}，其余 8 张用于校准。E2 测试序列为 office、backdoor，另 4 段用于校准。"
        "两个数据集分别校准。测试含 72 对合成变化和 338 对真实时间帧，同一背景或序列不跨集合。先在每个帧对上计算，再在场景内平均，最后场景等权。"
        "仅有两个真实测试场景，建议同时查看[分场景结果](metrics/prediction_by_scene.csv)。",
        "",
        "每个位置与层共同构成一个更新单元，K/V 任一 head 相对误差超过 0.10 即为高误差。优先更新高分单元。"
        "下表的 10%、25%、50% 是更新预算，对应 90%、75%、50% 的复用。静态误复用率为未更新静态单元中高误差的比例。"
        "Spearman 比较排序分数与真实最大相对误差。PR-AUC 采用按不同分数阶梯积分的平均精度 AP。没有正样本的召回率、缺少任一类别的 AP 和常数相关系数不参与均值。",
        "",
        "|数据|方法|高误差占比|ρ|AP|召回@10%|召回@25%|召回@50%|静态误复用@50%|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("E1", "E2"):
        for method in ("random", "patch", "layer", "combined", "oracle"):
            group = main[(main.dataset == name) & (main.method == method)].sort_values("update")
            a, b, c = group.itertuples()
            lines.append(
                f"|{name}|{method}|{a.high_rate:.2%}|{a.spearman:.3f}|{a.pr_auc:.3f}|{a.recall:.2%}|{b.recall:.2%}|{c.recall:.2%}|{c.static_risk:.2%}|"
            )
    lines += [
        "",
        "random 按随机分数排序，patch 使用 Patch MAE，layer 使用各层在校准集的高误差频率，combined 按层、全图 SSIM 和局部 MAE 查表。"
        f"SSIM 分界为 {GLOBAL_EDGES}，MAE 分界为 {PATCH_EDGES}。组合表使用 32 个该层先验伪样本平滑。"
        "oracle 使用真实当前缓存，作为排序参照。每对预算固定，因此即使 oracle 也可能无法覆盖全部高误差单元。"
        "阈值 0.05 和 0.20 只用于标签敏感性，不重新选择规则。",
        "",
        "![更新预算](figures/prediction.png)",
        "",
        "## 空间与层级规律",
        "",
        "E1 局部变化使用几何掩码，移动物体使用新旧区域并集。E2 以 RGB 平均绝对差超过 10/255 判定变化像素。格内超过 10% 为变化，0 为静态，其他为混合格。"
        "无变化格的帧对不进入距离曲线。距离为至最近变化格的欧氏距离向下取整。每个距离的有效样本数可能不同。",
        "",
        "|来源|变化|Patch MAE 与 K 误差 ρ|与 V 误差 ρ|静态 K|变化 K|静态 V|变化 V|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cor[cor.condition.isin(["A", "B", "temporal"])].itertuples():
        s = reg[(reg.condition == r.condition) & (reg.mask_threshold == 0.1)].set_index("region")
        lines.append(
            f"|{r.dataset}|{r.condition}|{r.K:.3f}|{r.V:.3f}|{s.loc['static','K']:.4f}|{s.loc['changed','K']:.4f}|{s.loc['static','V']:.4f}|{s.loc['changed','V']:.4f}|"
        )
    lines += [
        "",
        "![空间变化](figures/distance.png)",
        "",
        "![分层与 head](figures/layers.png)",
        "",
        "热图选 E1 首张背景 10% 遮挡，以及 E2 全部时间帧对中 SSIM 最接近中位数的一对。",
        "",
        "![逐位置热图](figures/maps.png)",
        "",
        "[划分清单](metrics/split.csv) · [阈值敏感性](metrics/prediction_summary.csv) · [有效样本数](metrics/defined_counts.csv)",
    ]
    (E3 / "report.md").write_text("\n".join(lines) + "\n")
