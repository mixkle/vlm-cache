"""One-page decision summary for the frozen CDnet and synthetic experiments."""

import pandas as pd
from vlm_cache.temporal import RUN, E2, E3, E4, prerequisites


def main():
    prerequisites("e2", "e3", "e4")
    data = pd.read_csv(E2 / "metrics/kv_pair_metrics.csv")
    d1 = data[(data.condition == "temporal") & (data.delta == 1)]
    pairs = data[data.condition == "temporal"]
    scenes = d1.groupby("sequence_id").layer_token_ratio.median()
    diff = data[data.condition == "cross"]
    sweep = pd.read_csv(E2 / "metrics/reuse_threshold_scan.csv")
    sweep = (
        sweep[sweep.pair_id.isin(d1.pair_id)]
        .groupby(["tau", "limit"])[["layer_token_ratio", "whole_token_ratio"]]
        .mean()
    )
    sweep.to_csv(E2 / "metrics/adjacent_thresholds.csv")
    pos = (
        pd.read_csv(E3 / "metrics/position_diagnostic.csv")
        .groupby("kv_type")
        .mean(numeric_only=True)
    )
    pred = pd.read_csv(E3 / "metrics/prediction_summary.csv")
    pred = pred[
        (pred.dataset == "E2") & (pred.threshold == 0.1) & (pred["update"] == 0.5)
    ].set_index("method")
    vqa = pd.read_csv(E4 / "metrics/summary.csv")
    full = vqa[vqa.method == "full"].iloc[0]
    stale = vqa[vqa.method == "stale"].iloc[0]
    change = vqa[(vqa.unit == "layer_token") & (vqa.method == "pixel") & (vqa.target == 0.5)].iloc[
        0
    ]
    lines = [
        "# RQ1 选题判断 · 真实时序、空间预测和缓存替换",
        "",
        f"实验覆盖 {len(scenes)} 段 CDnet 固定机位短序列、{len(pairs)} 个时间帧对及 12 张背景上的 48 道合成问答。模型为 Qwen2.5-VL-3B-Instruct，448×448、BF16、SDPA。",
        "",
        "## 1. 时间接近能降低误差，但严格候选比例有限",
        "",
        f"相邻帧 K/V 相对 L2 均值为 {d1.K_relative_l2_mean.mean():.3f} / {d1.V_relative_l2_mean.mean():.3f}，跨场景为 {diff.K_relative_l2_mean.mean():.3f} / {diff.V_relative_l2_mean.mean():.3f}。"
        f"主阈值下，相邻帧平均有 {d1.layer_token_ratio.mean():.2%} 的层与位置组合通过筛选，整 Token 比例为 {d1.whole_token_ratio.mean():.3%}。{int((scenes>=.50).sum())}/{len(scenes)} 段的中位数达到指导文档的 50% 参考值。",
        "",
        "|余弦下限|相对 L2 上限|候选组合|整 Token|",
        "|---:|---:|---:|---:|",
    ]
    for key in [(0.99, 0.1), (0.99, 0.2), (0.95, 0.2), (0.95, 0.3)]:
        r = sweep.loc[key]
        lines.append(f"|{key[0]}|{key[1]:.2f}|{r.layer_token_ratio:.2%}|{r.whole_token_ratio:.3%}|")
    lines += [
        "",
        "放宽阈值只会扩大数值候选集，安全替换仍需独立的任务验证。[E2 数据、置信区间和图表](e2/report.md)",
        "",
        "## 2. 整帧变化与空间定位的预测能力不同",
        "",
        f"按有效区域汇总后，帧对间像素差与 V 误差的平均 Spearman ρ 为 {pos.loc['V','pair_mean']:.3f}。同一帧对内比较不同位置时为 {pos.loc['V','across_positions']:.3f}，固定位置跨帧对比较时为 {pos.loc['V','fixed_position']:.3f}。这个补充诊断不能确定因果机制。",
        "",
        f"在 office、backdoor 两段留出视频中，{pred.loc['patch','high_rate']:.2%} 的单元至少有一个 head 相对误差超过 0.10。"
        f"只更新一半单元时，随机召回 {pred.loc['random','recall']:.2%}，像素差 {pred.loc['patch','recall']:.2%}，层号与图像特征组合 {pred.loc['combined','recall']:.2%}，真实误差排序 {pred.loc['oracle','recall']:.2%}。"
        "几乎所有单元都被标为高误差，随机排序也会得到很高的 AP，当前标签难以区分更新策略。[E3 划分、排序和空间诊断](e3/report.md)",
        "",
        "## 3. 合成任务中，选择复用位置影响新事件识别",
        "",
        f"完整推理对 {int(full.n_changed)} 道答案发生变化的题准确率为 {full.changed_acc:.2%}，完全使用旧缓存时为 {stale.changed_acc:.2%}。这组题只有红蓝和左右两个选项，统计采用 12 张背景上的配对结果。"
        "下表只显示变化题的准确率。随机结果是三个种子的均值。",
        "",
        "|选择单位|目标复用比例|实际比例|随机|像素差|真实 KV 误差|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for unit in ("token", "layer_token"):
        for r in (0.25, 0.5, 0.75, 0.9):
            g = vqa[(vqa.unit == unit) & (vqa.target == r)].set_index("method")
            lines.append(
                f"|{unit}|{r:.0%}|{g.actual.mean():.2%}|{g.loc['random','changed_acc']:.2%}|{g.loc['pixel','changed_acc']:.2%}|{g.loc['oracle','changed_acc']:.2%}|"
            )
    lines += [
        "",
        f"按层与位置选择时，50% 像素规则的整体准确率为 {change.acc:.2%}。单一方块在固定背景上的像素差直接揭示了任务目标。真实误差排序优先保护数值变化大的位置，不保证它们是答题所需的位置。"
        "E4 按全部视觉位置计算替换比例，包括填充区域。E2、E3 只在有效区域评估。三组数据与判据不同，不能把合成题的表现直接外推给自然视频。[E4 精确切分、统计区间和失败样本](e4/report.md)",
        "",
        "## 选题建议",
        "",
        "目前证据更支持研究固定机位下的任务相关选择性更新。直接按所有 head 联合数值阈值复用整 Token 的候选空间很小。下一步应在独立自然视频上冻结答案发生变化的问题，对比相同预算下的随机、像素和任务相关规则，单独报告新事件识别。"
        "在这一步之前，不宜宣称真实视频可以安全复用一半缓存。所有评估均已计算当前帧真实 KV，没有测得跳过计算或网络传输的实际收益。",
    ]
    (RUN / "temporal_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
