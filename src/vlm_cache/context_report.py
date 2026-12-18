"""Figures and Chinese report from test-source metrics only."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import write_json
from .context_cache import mark, require, verify_caches
from .context_data import CTX, ROOT
from .offset_statistics import geometry, performance, rho
from .plots import save

TITLES = [
    "图像关系与偏移距离",
    "视觉距离与偏移距离",
    "同位置 Token 近邻对照",
    "未见图像偏移预测",
    "上下文语义和偏移矩阵",
    "意图关系及词汇控制",
    "分层相关性和目标存在性",
    "未见改写与未见意图预测",
]
NAMES = [f"fig_c{c}_{i}" for c in (1, 2) for i in range(1, 5)]


def number(x):
    return f"{x:.4f}" if np.isfinite(x) else "NA"


def correlations(df, context):
    keys = ["K_or_V", "layer", "source_id" if context else "context_dst"]
    rows = []
    for key, g in df.groupby(keys):
        y = g.offset_dist.to_numpy()
        r = dict(zip(keys, key))
        if context:
            r.update(
                semantic=rho(1 - g.semantic_sim.to_numpy(), y),
                lexical=rho(1 - g.lexical_sim.to_numpy(), y),
            )
        else:
            r["visual"] = rho(g.visual_distance.to_numpy(), y)
        rows.append(r)
    return pd.DataFrame(rows)


def figures(folder, a, b, tok, stats, corr1, corr2):
    def finish(fig, i, title):
        save(
            fig,
            folder,
            NAMES[i],
            title,
            "Test originals unless noted  /  Layer -1 = all layers",
        )

    def panels():
        return plt.subplots(1, 2, figsize=(12, 4.6))

    fig, axes = panels()
    for ax, kind in zip(axes, "KV"):
        g = a[a.K_or_V == kind]
        g.groupby("image_relation")[["offset_dist", "offset_cos"]].mean().plot.bar(
            ax=ax, title=kind, rot=0
        )
    finish(fig, 0, "Image controls  /  A0 repeats and A1 variants include all splits")
    fig, axes = panels()
    for ax, kind in zip(axes, "KV"):
        g = a[(a.K_or_V == kind) & a.image_relation.isin(["middle", "A2", "A3"])]
        ax.scatter(g.visual_distance, g.offset_dist, s=7, alpha=0.18)
        d = g.groupby(pd.cut(g.visual_distance, 8, duplicates="drop"), observed=True)[
            ["visual_distance", "offset_dist"]
        ].mean()
        ax.plot(d.visual_distance, d.offset_dist, color="#c54b27")
        ax.set(xlabel="Patch distance", ylabel="Offset distance", title=kind)
        h = corr1[(corr1.K_or_V == kind) & (corr1.layer >= 0)].pivot(
            index="context_dst", columns="layer", values="visual"
        )
        inset = ax.inset_axes([0.05, 0.73, 0.39, 0.23])
        inset.imshow(h, aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
        inset.set(xticks=[], yticks=[], title="Spearman by layer")
    finish(fig, 1, "Visual proximity across independent images")
    fig, axes = panels()
    for ax, kind in zip(axes, "KV"):
        g = tok[tok.K_or_V == kind]
        g.pivot(
            index="distance_bin", columns="match_type", values="offset_dist_mean"
        ).plot(ax=ax, marker="o", title=kind)
        ax.set(xlabel="Patch distance bin (width 0.1)", ylabel="Offset distance")
    finish(fig, 2, "Nearest, random and far token matches")
    for i, exps in [(3, ["image", "direct"]), (7, ["rewrite", "axis"])]:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for row, exp in enumerate(exps):
            g = stats[(stats.metric == "G") & (stats.group == exp)].copy()
            g.loc[g.method.str.startswith("Random"), "method"] = "Random"
            for ax, col in zip(axes[row], ["estimate", "offset_error", "cache_error"]):
                g.pivot_table(
                    index="method", columns="K_or_V", values=col, dropna=False
                ).plot.bar(
                    ax=ax,
                    rot=30,
                    title=exp + " / " + ("G" if col == "estimate" else col),
                )
        finish(fig, i, "Held-out reconstruction  /  mean over folds and random seeds")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, (label, d) in enumerate(
        [("Example", b[b.source_id == sorted(b.source_id.unique())[0]]), ("Average", b)]
    ):
        for ax, col, kind in zip(
            axes[row], ["semantic_sim", "offset_dist", "offset_dist"], ["K", "K", "V"]
        ):
            matrix = (
                d[d.K_or_V == kind]
                .groupby(["context_a", "context_b"])[col]
                .mean()
                .unstack()
            )
            names = sorted(set(matrix.index) | set(matrix.columns))
            mat = matrix.reindex(index=names, columns=names)
            vals = mat.fillna(mat.T).to_numpy(copy=True)
            if col == "semantic_sim":
                vals = 1 - vals
            np.fill_diagonal(vals, 0)
            im = ax.imshow(vals, cmap="viridis")
            ax.set_title(
                label + " / " + ("Semantic" if col == "semantic_sim" else kind)
            )
            ax.set_xticks(range(0, len(names), 3), names[::3], rotation=60)
            fig.colorbar(im, ax=ax, shrink=0.76)
    finish(fig, 4, "Context distances")
    fig, axes = panels()
    for ax, kind in zip(axes, "KV"):
        g = b[b.K_or_V == kind]
        g.groupby(
            [(g.lexical_sim * 10).astype(int), "relation"]
        ).offset_dist.mean().unstack().plot(ax=ax, marker="o", title=kind)
        ax.set(xlabel="Jaccard bin (width 0.1)", ylabel="Offset distance")
    finish(fig, 5, "Intent relationships at comparable lexical overlap")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for row, kind in enumerate("KV"):
        g = corr2[(corr2.K_or_V == kind) & (corr2.layer >= 0)]
        g.groupby("layer")[["semantic", "lexical"]].mean().plot(
            ax=axes[row, 0], title=kind + " / Spearman"
        )
        g = b[(b.K_or_V == kind) & b.present.notna()]
        if len(g):
            g.groupby(
                ["axis", "relation", "present"]
            ).offset_dist.mean().unstack().plot.bar(
                ax=axes[row, 1], rot=10, title=kind + " / people (1), vehicles (2)"
            )
    finish(fig, 6, "Semantic and lexical distances  /  content controls")


def load_pairs(folder, which):
    # Filter prior to decoding the large pair detail tables.
    cond = [("scope", "==", "valid"), ("split", "==", "test")]
    filters = (
        [cond + [("transform", "==", "base")]]
        if which == "c2"
        else [cond, [("scope", "==", "valid"), ("image_relation", "in", ["A0", "A1"])]]
    )
    return pd.read_parquet(folder / (which + "_pair_metrics.parquet"), filters=filters)


def token_table(folder):
    parts = []
    keys = ["K_or_V", "match_type", "distance_bin"]
    for chunk in pd.read_csv(folder / "c1_token_summary.csv", chunksize=100000):
        x = chunk[chunk.split == "test"].copy()
        x["total"] = x.offset_dist_mean * x["count"]
        parts.append(x.groupby(keys)[["total", "count"]].sum())
    t = pd.concat(parts).groupby(level=[0, 1, 2]).sum().reset_index()
    t["offset_dist_mean"] = t.total / t["count"]
    t.to_csv(folder / "token_bins.csv", index=False)
    return t


def control_tables(folder, b):
    # Keep the per-image/head CSV remote. Pool numerators for nonzero coverage.
    keys = ["split", "transform", "context_src", "K_or_V", "layer", "head", "scope"]
    parts = []
    for x in pd.read_csv(folder / "offset_norms.csv", chunksize=100000):
        x["samples"] = 1
        parts.append(
            x.groupby(keys)[
                ["samples", "rms", "relative_norm", "near_zero_count", "valid_count"]
            ].sum()
        )
    summary = pd.concat(parts).groupby(level=list(range(len(keys)))).sum()
    for col in ("rms", "relative_norm"):
        summary[col] /= summary.samples
    summary["coverage"] = 1 - summary.near_zero_count / summary.valid_count
    summary.to_csv(folder / "offset_norm_summary.csv")
    hard = b[
        ((b.relation == "same") & (b.lexical_sim < 0.3))
        | ((b.relation == "opposite") & (b.lexical_sim >= 0.6))
    ]
    hard.groupby(["reference", "K_or_V", "axis", "relation"])[
        ["offset_dist", "offset_cos", "lexical_sim", "absolute_rms"]
    ].agg(["mean", "count"]).to_csv(folder / "lexical_challenges.csv")
    layered = b[(b.layer >= 0) & b.present.notna()]
    layered.groupby(["reference", "K_or_V", "layer", "axis", "relation", "present"])[
        ["offset_dist", "offset_cos", "absolute_rms"]
    ].mean().to_csv(folder / "content_by_layer.csv")


def report(stage):
    for key in ("c1", "c2"):
        require(stage, key)
    folder = ROOT / stage
    metrics = folder / "metrics"
    a, b = [load_pairs(metrics, c) for c in ("c1", "c2")]
    control_tables(metrics, b)
    natural = a[a.image_relation.isin(["A2", "A3", "middle"])]
    corr1 = correlations(natural, False)
    corr2 = correlations(b[b.reference == "P0"], True)
    corr1.to_csv(metrics / "c1_correlations.csv", index=False)
    corr2.to_csv(metrics / "c2_correlations.csv", index=False)
    a, b, natural = [g[g.layer == -1] for g in (a, b, natural)]
    pred = pd.concat(
        [pd.read_csv(metrics / (c + "_prediction.csv")) for c in ("c1", "c2")]
    )
    pred.to_csv(metrics / "prediction_metrics.csv", index=False)
    stats = pd.DataFrame(geometry(natural, b) + performance(pred))
    stats.to_csv(metrics / "statistics.csv", index=False)
    b.groupby(["reference", "K_or_V", "axis", "present", "relation"], dropna=False)[
        [
            "offset_dist",
            "offset_cos",
            "absolute_rms",
            "absolute_norm",
            "near_zero_fraction",
        ]
    ].mean().to_csv(metrics / "reference_controls.csv")
    a.groupby(["split", "K_or_V", "image_relation"])[
        ["offset_dist", "offset_cos", "visual_distance", "near_zero_fraction"]
    ].agg(["mean", "count"]).to_csv(metrics / "image_controls.csv")
    figures(
        folder, a, b[b.reference == "P0"], token_table(metrics), stats, corr1, corr2
    )
    generate_text(stage, stats, a, b)
    mark(stage, "reported")


def generate_text(stage, stats, a, b):
    folder = ROOT / stage
    checks = json.loads((ROOT / "c0/c0_checks.json").read_text())
    env = json.loads((ROOT / "environment.json").read_text())
    caches = pd.read_csv(folder / "metrics/cache_manifest.csv")
    lines = [
        "# 视觉 KV 的上下文偏移实验",
        "",
        (
            "仅用于流程验收。临时划分和小样本结果不可用于研究判断。"
            if stage == "smoke"
            else "仅评估固定英文等长指令和独立来源自然图像。"
        ),
        "",
        "## 环境与数据",
        "",
        f"Qwen2.5-VL-3B-Instruct，{env['gpu']}，Torch {env['torch']}，Transformers {env['transformers']}。BF16 推理，FP32 统计。模型版本 `{env['revision']}`。",
        f"{caches.image_id.nunique()} 张图像，共 {len(caches)} 次独立预填充，中位时延 {caches.prefill_ms.median():.2f} ms。每组视觉 KV 仅保留 256 个位置。MiniLM 版本为 `{env['semantic_revision']}`。",
        "",
        "## C0 因果对照",
        "",
        f"验收{'通过' if checks['passed'] else '未通过'}。重复及后缀对照使用相对误差，近零方向记为 NA。详见 [控制报告](../c0/report.md)。",
        "",
    ]
    for tag, x in checks["summary"].items():
        if tag[0] in "ABD":
            lines.append(
                f"- {tag} 的 P95 为 {number(x['p95'])}，最大值为 {number(x['max'])}。"
            )
    lines.extend(
        [
            "",
            "## C1 跨图像迁移",
            "",
            "固定转移后，在独立测试原图对内计算同位置有效区域平均视觉距离与偏移距离的 Spearman，再取各转移中位数。A0、A1 仅作对照。近邻参数只用验证集选择。direct 为四组非中性转移，image 额外使用中性参考。",
            "",
        ]
    )

    for kind in "KV":
        g = a[(a.K_or_V == kind) & (a.split == "test")]
        for rel in ["A1", "A2", "A3", "A4"]:
            sub = g[g.image_relation == rel]
            n = sub[["image_a", "image_b"]].drop_duplicates().shape[0]
            lines.append(
                f"- {kind} {rel} 涵盖 {n} 对，平均偏移距离 {number(sub.offset_dist.mean())}。"
            )
    lines.extend(
        [
            "",
            "[逐层与逐 Head 幅度](metrics/offset_norm_summary.csv) · [同位置近邻对照](metrics/token_bins.csv)",
            "",
        ]
    )

    def add_stats(df):
        lines.extend(
            [
                "|指标|组别|KV|折或主题|方法|参照|估计值|95% CI|来源数|",
                "|---|---|---|---|---|---|---:|---|---:|",
            ]
        )
        for x in df.fillna(
            {"method": "", "baseline": "", "fold": 0, "axis": 0}
        ).itertuples():
            lines.append(
                f"|{x.metric}|{x.group}|{x.K_or_V}|{int(x.fold or x.axis)}|{x.method}|{x.baseline}|{number(x.estimate)}|{number(x.CI_low)} 至 {number(x.CI_high)}|{x.source_count}|"
            )
        lines.append("")

    def images(first):
        for j in range(first, first + 4):
            lines.extend([f"![{TITLES[j]}](figures/{NAMES[j]}.png)", ""])

    add_stats(stats[stats.group.isin(["image", "direct"]) & (stats.metric != "G")])
    images(0)
    lines.extend(
        [
            "## C2 跨上下文迁移",
            "",
            "同图已知上下文偏移可用。rewrite 隐藏最后一种表达，axis 整体隐藏一对相反意图。词汇匹配在每图每主题内按 Jaccard 宽度 0.1 分箱，只保留同义和对立同时出现的区间。效应为对立距离减同义距离。P0_alt 用于参考敏感性分析。",
            "",
        ]
    )
    add_stats(stats[~stats.group.isin(["image", "direct"]) & (stats.metric != "G")])
    for kind in "KV":
        subset = stats[
            (stats.metric == "gain") & (stats.group == "axis") & (stats.K_or_V == kind)
        ]
        lines.append(
            f"- {kind} 未见主题各折平均 ΔG 为 {number(subset.estimate.mean())}。"
        )
    lines.extend(
        [
            "",
            "[低重叠同义与高重叠对立对照](metrics/lexical_challenges.csv) · [关注对象存在性](metrics/content_by_layer.csv)",
            "",
        ]
    )
    for kind in "KV":
        g = b[(b.K_or_V == kind) & (b.reference == "P0")]
        low = g[(g.relation == "same") & (g.lexical_sim < 0.3)]
        high = g[(g.relation == "opposite") & (g.lexical_sim >= 0.6)]
        lines.append(
            f"- {kind} 低重叠同义对与高重叠对立对的平均距离分别为 {number(low.offset_dist.mean())} 和 {number(high.offset_dist.mean())}。该对照未匹配词汇重叠。"
        )
        for axis, label in [(1, "人物"), (2, "交通工具")]:
            t = g[(g.axis == axis) & (g.relation == "opposite")]
            yes, no = t[t.present == True], t[t.present == False]
            lines.append(
                f"- {kind} 在有{label}的 {yes.source_id.nunique()} 张图与无{label}的 {no.source_id.nunique()} 张图上，对立指令平均距离分别为 {number(yes.offset_dist.mean())} 和 {number(no.offset_dist.mean())}。"
            )
    images(4)
    lines.extend(
        [
            "## 预测与反例",
            "",
            "G 按总残差能量计算，负值表示修正比直接复用差。统计表另含偏移误差、缓存误差、BF16 写回误差及覆盖率。区间基于来源图像配对重采样，图像对使用两端来源的重采样次数乘积。",
            "",
        ]
    )
    add_stats(stats[stats.metric == "G"])
    lines.extend(
        [
            "[汇总统计](metrics/statistics.csv) · [逐样本预测](metrics/prediction_metrics.csv) · [参考敏感性](metrics/reference_controls.csv)",
            "",
        ]
    )
    for kind in "KV":
        negative = stats[
            (stats.metric == "gain") & (stats.K_or_V == kind) & (stats.estimate <= 0)
        ]
        lines.append(
            f"- {kind} 有 {len(negative)} 组近邻方法未超过对照。独立原图对的近零方向比例为 {a[(a.K_or_V == kind) & a.image_relation.isin(['middle', 'A2', 'A3'])].near_zero_fraction.mean():.2%}。"
        )
    lines.extend(["", "## 研究决策", ""])
    if stage == "full":
        for kind in "KV":
            s = stats[stats.K_or_V == kind]

            def select(metric, group):
                return s[(s.metric == metric) & (s.group == group)]

            corr = select("rho", "image").iloc[0]
            gain = select("gain", "image").iloc[0]
            good = (
                corr.estimate >= CTX["rho_min"]
                and gain.estimate >= CTX["gain_min"]
                and gain.CI_low > 0
            )
            lines.append(
                f"- {kind} 的 C1 {'达到继续研究条件' if good else '尚无充分跨图像迁移证据'}。受控变体的局部规律须独立解释。"
            )
            effects = s[(s.metric == "semantic_effect") & (s.axis == 0)]
            stable = len(effects) == 2 and (effects.estimate > 0).all()
            for exp, label in [("rewrite", "未见改写"), ("axis", "未见主题")]:
                g = select("gain", exp)
                ok = (
                    stable
                    and g.estimate.notna().all()
                    and g.estimate.mean() >= CTX["gain_min"]
                )
                lines.append(
                    f"- {kind} 的 C2 {label}{'达到探索性阈值' if ok else '未达到探索性阈值'}。两种参考的匹配语义效应{'均为正' if stable else '未能同时确认为正'}。"
                )
    lines.extend(
        [
            "",
            "本轮检验视觉特征与文本语义能否支持无训练偏移迁移。与 KVCOMM 的文本近邻、Kamera 和 KVCMAS 的低秩修正以及视觉表示功能研究相比，此处只检验同模型、单图、等长指令下的偏移规律。四个主题轴无法代表全部新 Agent。未测试问答、通信和端到端加速。",
        ]
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n")


def verify(stage):
    require(stage, "reported")
    verify_caches(stage)
    folder = ROOT / stage
    metrics = folder / "metrics"
    files = [
        folder / "report.md",
        *[folder / "figures" / (name + ".png") for name in NAMES],
    ]
    files += [
        metrics / name
        for name in [
            "offset_norms.csv",
            "statistics.csv",
            "prediction_metrics.csv",
            "c1_token_summary.csv",
            "c1_pair_metrics.parquet",
            "c2_pair_metrics.parquet",
        ]
    ]
    if not all(p.is_file() and p.stat().st_size for p in files):
        raise ValueError("Incomplete report")
    pred = pd.read_csv(metrics / "prediction_metrics.csv")
    test = pred[pred.split == "test"]
    if set(test.experiment) != {"axis", "rewrite", "image", "direct"} or len(
        test[test.experiment == "axis"].fold.unique()
    ) != (4 if stage == "full" else 2):
        raise ValueError("Incomplete folds")
    if (
        not np.isfinite(
            pred[
                [
                    "error_sq",
                    "truth_sq",
                    "cache_error",
                    "offset_error",
                    "writeback_error",
                ]
            ]
        )
        .all()
        .all()
    ):
        raise ValueError("Invalid reconstruction")
    if (
        not np.allclose(pred[pred.method == "Zero"].G.dropna(), 0)
        or (pred[pred.method == "True"].error_sq > 0).any()
    ):
        raise ValueError("Invalid control prediction")
    write_json(
        folder / "verification.json",
        dict(passed=True, files=[p.name for p in files], predictions=len(pred)),
    )
    mark(stage)
