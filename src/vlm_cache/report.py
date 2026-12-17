"""Render a Chinese summary from measured metrics only."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import CFG, RUN, OUT, STAGE, write_json, fingerprint
from .stats import pair_data

LABELS = dict(A="局部遮挡", B="物体移动", C="亮度变化", D="相机平移", same="同图重复", cross="跨场景")
TITLES = [
    "受控输入示例",
    "图像 SSIM 与 K/V 余弦相似度",
    "图像 MAE 与 K/V 相对误差",
    "变化强度与 K/V 误差",
    "变化强度与候选比例",
    "各层误差与候选比例",
    "遮挡掩码与 K/V 空间误差",
    "静态与变化区域",
    "阈值敏感性",
    "各组误差累积分布",
]


def report():
    folder = OUT / "metrics"
    df = pair_data(folder)
    n = df.background.nunique()
    count = df.pair_id.nunique()
    frames = pd.read_csv(OUT / "manifests/frames.csv")
    e0 = json.loads((RUN / "e0/passed.json").read_text())
    if e0["fingerprint"] != fingerprint():
        raise ValueError("E0 must be repeated for this configuration")
    assert n == (3 if STAGE == "smoke" else len(CFG["backgrounds"]))
    assert count == n * 20 and len(df) == 2 * count and len(frames) == 21 * n
    assert df.groupby(["background", "kv_type"]).size().eq(20).all()
    assert (
        np.isfinite(
            df[["relative_l2_mean", "cosine_mean", "layer_token_ratio", "whole_token_ratio"]]
        )
        .all()
        .all()
    )
    assert (
        pq.ParquetFile(folder / "kv_token_metrics.parquet").metadata.num_rows
        == count * 36 * 256 * 4
    )
    assert len(pd.read_csv(folder / "reuse_threshold_scan.csv")) == 20 * count
    assert len(list((OUT / "figures").glob("fig*.png"))) == 10
    if df[df.condition == "same"].relative_l2_p95.max() > CFG["e0_tolerance"]:
        raise ValueError("E1 repeated-image consistency failed")
    card = json.loads((OUT / "gpu.json").read_text())
    layers = pd.read_csv(folder / "kv_layer_metrics.csv")
    regions = pd.read_csv(folder / "region_metrics.csv")
    boot = pd.read_csv(folder / "bootstrap_summary.csv")
    corr = pd.read_csv(folder / "correlation_summary.csv")
    controlled = df[df.condition.isin(list("ABCD"))]
    rare = controlled.nlargest(1, "relative_l2_mean").iloc[0]
    local = df[(df.condition == "A") & (df.level == 0.01) & (df.kv_type == "K")].iloc[0]
    ref = df[(df.condition == "cross") & (df.kv_type == "K")]
    tau, limit = CFG["primary"]

    def percent(v):
        return f"{v*100:.2f}%"

    def interval(c, l, metric):
        row = boot[
            (boot.condition == c)
            & (boot.level == l)
            & (boot.kv_type == "K")
            & (boot.metric == metric)
        ].iloc[0]
        return f"{percent(row['mean'])} [{percent(row.low)}, {percent(row.high)}]"

    title = "小规模检查" if STAGE == "smoke" else "完整受控实验"
    lines = [
        f"# RQ1 视觉 KV Cache 预实验 · {title}",
        "",
        f"使用 {n} 张独立背景构造 {count} 对图像。表中每个条件先按帧对汇总，再对背景等权平均。",
        "",
        "## 核心观察",
        "",
        f"- 1% 遮挡下，满足联合阈值的层与 Token 组合占 {interval('A',.01,'layer_token_ratio')}，"
        f"跨全部层均通过的 Token 占 {interval('A',.01,'whole_token_ratio')}。方括号为 95% 置信区间。",
        f"- 跨场景对照中，候选比例均值为 {percent(ref.layer_token_ratio.mean())}，"
        f"完整 Token 比例均值为 {percent(ref.whole_token_ratio.mean())}。",
        f"- 受控组内平均相对误差最高的是 {rare.pair_id} 的 {rare.kv_type}，误差为 {rare.relative_l2_mean:.4f}。"
        "该样本保留在统计中。",
        "",
        "## 实验设置与 E0",
        "",
        f"{CFG['model']}，448 × 448，{e0['dtype']}，SDPA，单张 {card['name']}（物理编号 {card['index']}）。"
        f"共 {len(frames)} 个独立输入记录。每帧独立 Prefill，使用相同文本、图像位置及 mRoPE 坐标。",
        "",
        (RUN / "e0/e0_report.md").read_text().split("![")[0].replace("# E0 缓存一致性检查", "").strip(),
        "",
        "[查看 E0 报告及分布图](../e0/e0_report.md) · [背景图片清单](manifests/sources.json) · [背景图总览](manifests/backgrounds.png)",
        "",
        "## 各变化等级",
        "",
        f"误差按有效视觉位置、KV head 和层取平均。候选要求 K 和 V 所有 head 的余弦均 ≥ {tau} 且相对 L2 均 ≤ {limit}。"
        "整 Token 还要求全部 36 层通过。亮度给出倍率，位移以像素计，遮挡面积以有效区域为分母。",
        "",
        "|条件|强度|SSIM|K 余弦|V 余弦|K 相对 L2|V 相对 L2|层与 Token 组合|整 Token|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (c, l), group in df.groupby(["condition", "level"]):
        s = group.groupby("kv_type").mean(numeric_only=True)
        k, v = s.loc["K"], s.loc["V"]
        label = percent(l) if c == "A" else (f"{l:g}" if c in "BCD" else "—")
        lines.append(
            f"|{LABELS[c]}|{label}|{k.ssim:.4f}|{k.cosine_mean:.4f}|{v.cosine_mean:.4f}|"
            f"{k.relative_l2_mean:.4f}|{v.relative_l2_mean:.4f}|{percent(k.layer_token_ratio)}|{percent(k.whole_token_ratio)}|"
        )
    lines += [
        "",
        "## 相关性与空间差异",
        "",
        f"每张背景单独计算 Spearman ρ，再对背景取平均。置信区间通过按背景重采样 {CFG['bootstrap']} 次计算。"
        "常数序列不参与相关系数汇总。每组仅有 4 或 5 个强度点，相关系数只作趋势参考。",
        "",
        "|变化|KV|MAE 与相对 L2 的平均 ρ|95% 区间|有效背景数|",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in corr[(corr.method == "spearman") & (corr.x == "mae")].iterrows():
        lines.append(
            f"|{LABELS[r.condition]}|{r.kv_type}|{r['mean']:.3f}|[{r.low:.3f}, {r.high:.3f}]|{r.n}|"
        )
    lines += ["", "变化格的几何掩码覆盖超过 10%，静态格覆盖为零。物体移动采用两位置并集，包含重叠部分。", ""]
    for c in "AB":
        for k in "KV":
            g = (
                regions[(regions.condition == c) & (regions.kv_type == k)]
                .groupby("area")
                .relative_l2_mean.mean()
            )
            lines.append(
                f"- {LABELS[c]}的 {k} 平均相对 L2 在静态格为 {g['static']:.4f}，在变化格为 {g['changed']:.4f}。"
            )
    lines += ["", "## 层级与后续判断", ""]
    for k in "KV":
        g = layers[(layers.kv_type == k) & (layers.condition.isin(list("ABCD")))]
        vals = g.groupby(g.layer // 12).relative_l2_mean.mean()
        lines.append(
            f"- {k} 在 0–11、12–23、24–35 层的平均相对 L2 依次为 " + "、".join(f"{v:.4f}" for v in vals) + "。"
        )
    a = df[(df.condition == "A") & (df.level == local.level) & (df.kv_type == "K")].set_index(
        "background"
    )
    ratio = (
        a.layer_token_ratio > ref.set_index("background").layer_token_ratio.reindex(a.index)
    ).sum()
    lines += [
        "",
        f"在 {ratio}/{n} 张背景上，1% 遮挡的候选比例高于对应跨场景对照。"
        + (
            "建议进入 E2 固定相机真实序列验证，并在 E3 分析敏感层与区域。"
            if ratio > n / 2
            else "小幅遮挡未在多数背景上显示候选比例优势，建议先检查阈值、误差分布与区域传播。"
        ),
        "",
        "这些图像来自固定的一组 COCO 场景。E1 缺少真实时间序列和下游任务评价，"
        "候选比例不能证明替换后的问答质量、实际加速或带宽收益。进入 E4 后需单独检验新事件识别。"
        "跨场景对照重复使用背景，置信区间只表示本次配对下的描述性波动。",
        "",
        "## 图表",
        "",
    ]
    for i, title in enumerate(TITLES, 1):
        lines.extend([f"### {i}. {title}", "", f"![{title}](figures/fig{i:02}.png)", ""])
    (OUT / "report.md").write_text("\n".join(lines))
    write_json(OUT / "passed.json", dict(**e0, n_pairs=count, n_frames=len(frames)))
    print("Report complete", OUT / "report.md")
