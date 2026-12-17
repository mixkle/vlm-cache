import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from vlm_cache.config import sha
from vlm_cache.plots import COLORS, save
from vlm_cache.stats import bootstrap
from vlm_cache.temporal import E4, P, finish


def summarize(df):
    df = df.copy()
    df["drop"] = (df.full_answer == df.gt_answer).astype(float) - df.correct.astype(float)
    df["prob_shift"] = df.delta_p_A.abs()
    keys = ["unit", "method", "ratio_target", "question_id", "background", "event", "changed_event"]
    # A random seed is a replicate, not an independent question.
    per_question = df.groupby(keys, as_index=False)[
        ["correct", "drop", "agreement", "stale_answer", "kl", "ratio_actual", "prob_shift"]
    ].mean()
    rows = []
    for (unit, method, target), group in per_question.groupby(keys[:3]):
        changed = group[group.changed_event]
        record = dict(
            unit=unit,
            method=method,
            target=target,
            actual=group.ratio_actual.mean(),
            n=len(group),
            n_changed=len(changed),
            agreement=group.agreement.mean(),
            stale_error=changed.stale_answer.mean(),
            kl=group.kl.mean(),
            probability_shift=group.prob_shift.mean(),
            changed_kl=changed.kl.mean(),
        )
        for prefix, sample in [("", group), ("changed_", changed)]:
            for metric, key in [("correct", "acc"), ("drop", "drop")]:
                value, lo, hi = bootstrap(sample.groupby("background")[metric].mean())
                record[prefix + key] = value
                record[prefix + key + "_low"] = lo
                record[prefix + key + "_high"] = hi
        rows.append(record)
    return pd.DataFrame(rows), per_question


def main():
    metrics = E4 / "metrics"
    m = E4 / "manifests/questions.csv"
    assert sha(m) == json.loads((E4 / "manifests/frozen.json").read_text())["sha256"]
    questions = pd.read_csv(m).set_index("question_id")
    df = pd.read_csv(metrics / "reuse_metrics.csv")
    gate = pd.read_csv(metrics / "exact_split.csv")
    assert len(gate) == 48 and (gate.full == gate.exact).all()
    assert (
        gate.kl.max() <= P["split_max_kl"] and gate.relative_l2.max() <= P["split_max_relative_l2"]
    )
    assert len(df) == 48 * 43 and df.question_id.nunique() == 48
    assert not df.duplicated(["question_id", "method", "unit", "ratio_target", "seed"]).any()
    assert (df[df.method == "stale"].history_pred == df[df.method == "stale"].reuse_answer).all()
    assert np.isfinite(df.kl).all() and df.kl.min() >= 0
    table, qp = summarize(df)
    assert (table.n == 48).all() and (table.n_changed == 24).all()
    table.to_csv(metrics / "summary.csv", index=False)
    qp.to_csv(metrics / "paired_questions.csv", index=False)
    qp.groupby(["unit", "method", "ratio_target", "event"])[
        ["correct", "kl", "agreement"]
    ].mean().to_csv(metrics / "events.csv")
    full = table[table.method == "full"].iloc[0]
    stale = table[table.method == "stale"].iloc[0]
    labels = {"token": "Token", "layer_token": "Layer-token", "uniform": "All"}
    for key, caption in [("acc", "Accuracy"), ("kl", "KL (full to reuse)")]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for axrow, unit in zip(axes, ["token", "layer_token"]):
            for ax, sub in zip(axrow, ["", "changed_"]):
                for color, method in zip(COLORS, ["random", "pixel", "oracle"]):
                    subset = table[(table.method == method) & (table.unit == unit)]
                    curve = pd.concat(
                        [table[table.method == "exact"], subset, table[table.method == "stale"]]
                    ).sort_values("actual")
                    ax.plot(curve.actual, curve[sub + key], "o-", color=color, label=method)
                ax.axhline(full[sub + key], ls=":", color="#293748", label="full")
                ax.set(
                    xlabel="Actual reuse fraction",
                    ylabel=caption,
                    title=labels[unit] + (" / changed (24)" if sub else " / all (48)"),
                )
                if key == "acc":
                    ax.set_ylim(-0.05, 1.08)
                ax.legend(fontsize=8)
        save(
            fig,
            E4,
            key,
            caption + " under visual KV replacement",
            "12 backgrounds   •   paired means, 3 seeds for random   •   endpoints: exact split and stale",
        )
    fail = df[(df.changed_event) & (df.full_answer == df.gt_answer) & ~df.correct].copy()
    fail["priority"] = fail.method.map({"pixel": 0, "oracle": 1, "random": 2, "stale": 3})
    cases = (
        fail.sort_values(["priority", "ratio_actual", "kl"], ascending=[True, True, False])
        .drop_duplicates("question_id")
        .head(4)
    )
    cases.to_csv(metrics / "examples.csv", index=False)
    if len(cases):
        maps = np.load(E4 / "error_maps.npz")
        fig, grid = plt.subplots(len(cases), 3, figsize=(10, len(cases) * 3 + 1), squeeze=False)
        for axes, r in zip(grid, cases.itertuples()):
            q = questions.loc[r.question_id]
            for ax, side in zip(axes, "ab"):
                ax.imshow(Image.open(q["image_" + side]))
                ax.set_title(
                    ("Historical " if side == "a" else "Current ")
                    + q["option_" + (q.history_answer if side == "a" else q.gt_answer)]
                )
            im = axes[2].imshow(maps[r.question_id].reshape(16, 16), cmap="magma")
            fig.colorbar(im, ax=axes[2], shrink=0.75)
            axes[2].set_title(
                f"{r.method} {r.unit} {r.ratio_actual:.0%}\nFull {q['option_'+r.full_answer]} / Reuse {q['option_'+r.reuse_answer]}",
                fontsize=10,
            )
            for ax in axes:
                ax.axis("off")
        save(
            fig,
            E4,
            "failures",
            "Changed-event failures",
            "Per-token error: mean across layers of maximum head and K/V relative L2",
        )
    fmt = lambda v: f"{v:.2%}"
    lines = [
        "# E4 历史视觉缓存替换与合成问答",
        "",
        "每张 COCO 背景上构造四道二选一题，分别为同图、轻微位移、颜色切换和左右换位。后两类共 24 道，正确答案随图像改变。"
        "全部 48 道题在推理前固定，按首个回答位置的单 Token 选项 A、B 比较分数。实验使用固定规则，不根据模型表现改题。",
        "",
        f"Full Prefill 整体准确率为 {fmt(full.acc)}，变化事件准确率为 {fmt(full.changed_acc)}。完全沿用历史视觉缓存时两者为 {fmt(stale.acc)} 和 {fmt(stale.changed_acc)}。"
        f"Exact Split 与原始选项一致 {len(gate)}/{len(gate)}，全词表最大 KL 为 {gate.kl.max():.6f}，logits 最大相对 L2 为 {gate.relative_l2.max():.5f}。完全替换时选项与历史独立推理全部一致。",
        "每次从当前前缀克隆缓存，在最后一个视觉位置切分，单独替换图像 K/V 的所有 head，清空后缀并用原始 mRoPE 和绝对 cache position 重算。"
        "比例分母包含 256 个视觉位置，其中包括填充区域。Oracle 用当前真实误差的最大 head 与 K/V 值排序，跨层统一时按层平均。像素规则按 Patch MAE 从小到大复用，同分用固定随机顺序。",
        "",
        "## 50% 实际替换",
        "",
        "|选择单元|方法|准确率|整体下降 pp [95% 区间]|变化准确率|变化下降 pp [95% 区间]|误答历史答案|与 Full 一致|KL|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table[table.target == 0.5].itertuples():
        lines.append(
            f"|{r.unit}|{r.method}|{fmt(r.acc)}|{r.drop*100:.2f} [{r.drop_low*100:.2f}, {r.drop_high*100:.2f}]|{fmt(r.changed_acc)}|{r.changed_drop*100:.2f} [{r.changed_drop_low*100:.2f}, {r.changed_drop_high*100:.2f}]|{fmt(r.stale_error)}|{fmt(r.agreement)}|{r.kl:.4f}|"
        )
    lines += [
        "",
        "随机方法先对三个种子求平均，再按背景成组重采样 1,000 次。下降为 Full 减复用准确率。变化题只有两个选项，答错必然选中历史答案，不能据此单独证明历史偏置。"
        "0% 与 100% 分别共用 Exact Split 和 Stale 两个端点。KL 取全词表 FP32 的 KL(full ‖ reuse)，表中为逐题平均。",
        "",
        "## 解释范围",
        "",
    ]
    if full.acc < 0.8:
        lines.append("Full Prefill 低于 80%，本组需先复查任务与标注，不能据答案一致率判断可行性。")
    else:
        for r in table[(table.target == 0.5) & (table.method == "pixel")].itertuples():
            decision = "符合" if r.drop <= 0.05 + 1e-8 and r.changed_drop <= 0.10 + 1e-8 else "超出"
            lines.append(f"- {r.unit} 像素规则的点估计{decision}整体 5 pp、变化事件 10 pp 的探索性下降预算。")
    lines += [
        "",
        "单一彩色方块和固定问题显著简化了视觉理解，且仅有 12 张背景。即使下降为零也无法证明非劣效。当前帧完整缓存已计算，未测量实际加速或通信节省。",
        "",
        "![准确率](figures/acc.png)",
        "",
        "![KL](figures/kl.png)",
        "",
        "[汇总与置信区间](metrics/summary.csv) · [逐题记录](metrics/reuse_metrics.csv) · [题目与标签](manifests/questions.csv)",
    ]
    if len(cases):
        lines += ["", "![失败示例](figures/failures.png)"]
    (E4 / "report.md").write_text("\n".join(lines) + "\n")
    finish(E4, n_questions=len(questions), n_trials=len(df), exact_kl_max=float(gate.kl.max()))
    print("E4 complete", len(df), "trials")


if __name__ == "__main__":
    main()
