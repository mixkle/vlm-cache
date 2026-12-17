"""Post-hoc diagnostic. Compare variation across patches with variation at fixed positions."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import rankdata
from vlm_cache.config import RUN
from vlm_cache.temporal import E2, E3, FRAMES, prerequisites
from vlm_cache.plots import save, COLORS
from vlm_cache.cache import load_visual_cache
from vlm_cache.prediction import rho


def rank_corr(x, y):
    a, b = rankdata(x, axis=0), rankdata(y, axis=0)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.divide((a * b).sum(axis=0), den, out=np.full(den.shape, np.nan), where=den > 0)


def check_one(pair, valid, patch, err):
    # Direct 28x28 slices and float64 norms from original stored frames and tensors.
    a, b = [
        np.asarray(Image.open(FRAMES / f"{fid}.png"), float) for fid in (pair.frame_a, pair.frame_b)
    ]
    actual = []
    for idx in np.flatnonzero(valid):
        y, x = divmod(idx, 16)
        sl = np.s_[y * 28 : (y + 1) * 28, x * 28 : (x + 1) * 28]
        actual.append(np.abs(b[sl] - a[sl]).mean() / 255.0)
    np.testing.assert_allclose(patch, actual, rtol=2e-5, atol=1e-7)
    old, new = [
        load_visual_cache(RUN / "cache" / f"{fid}.safetensors")[0]
        for fid in (pair.frame_a, pair.frame_b)
    ]
    for j, k in enumerate("KV"):
        x, y = old[k].double().numpy(), new[k].double().numpy()
        e = np.linalg.norm(x - y, axis=-1) / (np.linalg.norm(y, axis=-1) + 1e-8)
        np.testing.assert_allclose(err[j], e.mean((0, 1))[valid], rtol=1e-5, atol=1e-7)


def main():
    prerequisites("e2", "e3")
    source = pq.ParquetFile(E2 / "metrics/kv_token_metrics.parquet")
    pairs = pd.read_csv(E2 / "manifests/pairs.csv")
    results = []
    for scene, rows in pairs[pairs.condition == "temporal"].groupby("sequence_id"):
        patches, errors = [], []
        for i, pair in enumerate(rows.itertuples()):
            table = source.read_row_groups(
                [2 * pair.Index, 2 * pair.Index + 1], columns=["valid", "patch_mae", "relative_l2"]
            )
            valid = table["valid"].to_numpy()[:256]
            patch = table["patch_mae"].to_numpy()[:256][valid]
            err = table["relative_l2"].to_numpy().reshape(2, 72, 256).mean(1)[:, valid]
            if i in (0, 39, 77, 113, 145):
                check_one(pair, valid, patch, err)
            patches.append(patch)
            errors.append(err)
        x = np.stack(patches)
        for j, k in enumerate("KV"):
            y = np.stack(errors)[:, j]
            at_location = rank_corr(x, y)
            across_location = rank_corr(x.T, y.T)
            results.append(
                dict(
                    scene=scene,
                    kv_type=k,
                    pair_mean=rho(x.mean(1), y.mean(1)),
                    across_positions=np.nanmean(across_location),
                    fixed_position=np.nanmean(at_location),
                    position_count=np.isfinite(at_location).sum(),
                    pair_count=np.isfinite(across_location).sum(),
                )
            )
    df = pd.DataFrame(results)
    df.to_csv(E3 / "metrics/position_diagnostic.csv", index=False)
    check = pd.read_csv(E3 / "metrics/patch_correlation.csv")
    for row in df.itertuples():
        assert (
            abs(row.across_positions - check[check.scene == row.scene][row.kv_type].mean()) < 1e-4
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, k in zip(axes, "KV"):
        block = df[df.kv_type == k]
        x = np.arange(len(block))
        for i, (field, label) in enumerate(
            [
                ("pair_mean", "Pair averages"),
                ("across_positions", "Across locations"),
                ("fixed_position", "Fixed location"),
            ]
        ):
            ax.bar(x + (i - 1) * 0.26, block[field], width=0.26, label=label, color=COLORS[i])
        ax.axhline(0, color="#455565", lw=0.8)
        ax.set(
            xticks=x,
            xticklabels=block.scene,
            ylabel="Spearman correlation",
            title=k,
            ylim=(-0.65, 1.3),
        )
        ax.tick_params(axis="x", rotation=25)
        ax.legend(ncol=2, fontsize=8)
    save(
        fig,
        E3,
        "positions",
        "Three ways to compare local change with cache error",
        "6 scenes, 169 pairs per scene   •   28 x 28 cells   •   descriptive follow-up",
    )
    avg = df.groupby("kv_type").mean(numeric_only=True)
    report = E3 / "report.md"
    heading = "## 补充诊断"
    text = report.read_text().split(heading)[0].rstrip()
    lines = [
        text,
        "",
        heading + " · 同一位置与不同位置的区别",
        "",
        "观察到真实视频中的空间相关系数为负后，追加以下描述性检查。所有计算使用相同的完整有效网格。第一行先对各帧对内的位置取均值，再在每段视频的 169 对中求相关。第二行对每对图像在不同位置间求相关。第三行固定一个网格位置，在 169 对中求相关。各项先在场景内平均，再对六段视频等权平均。",
        "",
        "|比较方式|K 的 Spearman ρ|V 的 Spearman ρ|",
        "|---|---:|---:|",
    ]
    for field, label in [
        ("pair_mean", "帧对均值"),
        ("across_positions", "同一帧对的不同位置"),
        ("fixed_position", "固定位置的不同帧对"),
    ]:
        lines.append(f"|{label}|{avg.loc['K',field]:.3f}|{avg.loc['V',field]:.3f}|")
    lines += [
        "",
        "每个场景、每个时间间隔各取第一对，共 30 对。直接切片原始输入的 28×28 像素区域，并以 FP64 对保存的缓存重新计算相对误差，均与明细一致。相关方向取决于比较对象。整帧变化可以帮助判断总体误差，不能由此推断哪些空间位置应该优先更新。",
        "",
        "![三种相关性](figures/positions.png)",
        "",
        "[各序列相关性](metrics/position_diagnostic.csv)",
    ]
    report.write_text("\n".join(lines) + "\n")
    print("30 direct patch / float64 KV checks passed")
    print(df.groupby("kv_type").mean(numeric_only=True))


if __name__ == "__main__":
    main()
