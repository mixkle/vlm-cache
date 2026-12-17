"""Figures for the controlled image experiment. Every figure uses the same K/V colors."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq

from .config import CFG, DATA, OUT
from .stats import pair_data

LABEL = dict(
    A="Occlusion",
    B="Object shift",
    C="Brightness",
    D="Camera shift",
    same="Same",
    cross="Cross-scene",
)
UNIT = ["Area fraction", "Shift (px)", "Brightness multiplier", "Shift (px)"]
COLORS = ["#09689c", "#cf552d"]
TITLES = [
    "Controlled changes",
    "Image structure and KV direction",
    "Pixel and cache error",
    "Response to controlled changes",
    "Candidate reuse under joint K/V thresholds",
    "Layer sensitivity",
    "Spatial propagation of error",
    "Changed and static regions",
    "Sensitivity to reuse thresholds",
    "Distribution of pair errors",
]


def render():
    folder = OUT / "metrics"
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    df = pair_data(folder)
    bg = CFG["backgrounds"][0]
    n = df.background.nunique()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "figure.dpi": 110,
            "pdf.fonttype": 42,
        }
    )

    def finish(fig, number, note, layout=True):
        fig.suptitle(
            f"{number:02}   {TITLES[number-1]}",
            x=0.04,
            ha="left",
            y=0.98,
            fontsize=15,
            fontweight="bold",
            color="#183349",
        )
        fig.text(
            0.04, 0.025, f"Qwen2.5-VL-3B  /  448 x 448   •   {note}", fontsize=9, color="#465b6b"
        )
        if layout:
            fig.tight_layout(rect=[0.02, 0.075, 0.99, 0.91])
        for ext in ["png", "pdf"]:
            fig.savefig(dest / f"fig{number:02}.{ext}", dpi=160)
        plt.close(fig)

    example = df[(df.background == bg) & (df.kv_type == "K")]
    fig, axes = plt.subplots(4, 6, figsize=(12, 8))
    for line, c in zip(axes, "ABCD"):
        subset = example[example.condition == c]
        for ax in line:
            ax.axis("off")
        anchor = "object" if c == "B" else "base"
        line[0].imshow(Image.open(DATA / f"{bg}_{anchor}.png"))
        line[0].set_title(LABEL[c])
        for ax, row in zip(line[1:], subset.itertuples()):
            ax.imshow(Image.open(DATA / f"{row.pair_id}.png"))
            ax.set_title(f"{row.level:g}")
    finish(fig, 1, f"COCO {bg}   •   reference in first column, 18 variants")

    for number, x, y, xlabel, ylabel in [
        (2, "ssim", "cosine_mean", "SSIM", "Mean cosine"),
        (3, "mae", "relative_l2_mean", "RGB MAE", "Relative L2"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, c in zip(axes.flat, "ABCD"):
            for k, color in zip("KV", COLORS):
                sub = df[(df.condition == c) & (df.kv_type == k)].sort_values(x)
                ax.scatter(sub[x], sub[y], s=17, alpha=0.62, label=k, color=color)
                trend = sub.groupby("level")[[x, y]].mean().sort_values(x)
                ax.plot(trend[x], trend[y], color=color)
            ax.set(title=LABEL[c], xlabel=xlabel, ylabel=ylabel)
            ax.legend()
        finish(
            fig,
            number,
            f"{n} backgrounds   •   pair means over valid tokens, heads and layers   •   lines join level means",
        )

    boot = pd.read_csv(folder / "bootstrap_summary.csv")
    for number, metrics, ylabel in [
        (4, [("relative_l2_mean", "K", "K"), ("relative_l2_mean", "V", "V")], "Relative L2"),
        (
            5,
            [("layer_token_ratio", "K", "Layer-token"), ("whole_token_ratio", "K", "Whole token")],
            "Candidate fraction",
        ),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, c, unit in zip(axes.flat, "ABCD", UNIT):
            for (metric, k, label), color in zip(metrics, COLORS):
                s = boot[
                    (boot.condition == c) & (boot.metric == metric) & (boot.kv_type == k)
                ].sort_values("level")
                ax.plot(s.level, s["mean"], "o-", label=label, color=color)
                ax.fill_between(s.level, s.low, s.high, alpha=0.15, color=color)
            ax.set(title=LABEL[c], xlabel=unit, ylabel=ylabel, xticks=s.level)
            if number == 5:
                ax.set_ylim(-0.03, 1.03)
            ax.legend()
        finish(
            fig,
            number,
            f"{n} backgrounds   •   valid tokens   •   mean and 95% background bootstrap CI",
        )

    layers = pd.read_csv(folder / "kv_layer_metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for c in "ABCD":
        sub = layers[layers.condition == c]
        for ax, k in zip(axes, "KV"):
            ax.plot(sub[sub.kv_type == k].groupby("layer").relative_l2_mean.mean(), label=LABEL[c])
            ax.set(title=f"{k} relative L2", xlabel="Layer index")
        axes[2].plot(
            sub[sub.kv_type == "K"].groupby("layer").layer_token_ratio.mean(), label=LABEL[c]
        )
    axes[2].set(title="Joint candidate fraction", xlabel="Layer index")
    axes[2].legend(fontsize=8)
    finish(
        fig,
        6,
        f"{n} backgrounds   •   mean over valid tokens, heads and levels within each condition",
    )

    pid = example[example.condition == "A"].iloc[2].pair_id
    part = pq.read_table(
        folder / "kv_token_metrics.parquet", filters=[("pair_id", "=", pid)]
    ).to_pandas()
    part["depth"] = part.layer // 12
    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    fig.subplots_adjust(top=0.84, bottom=0.12, wspace=0.12, hspace=0.27, right=0.87)
    axes[0, 0].imshow(Image.open(DATA / f"{pid}.png"))
    axes[0, 0].set_title("Occluded input")
    axes[1, 0].imshow(Image.open(DATA / f"{pid}_mask.png"), cmap="gray")
    axes[1, 0].set_title("Mask")
    maps = part[part.valid].groupby(["kv_type", "depth", "token_idx"]).relative_l2.mean()
    for row, k in zip(axes, "KV"):
        for ax, depth in zip(row[1:], range(3)):
            values = maps.loc[k, depth].reindex(range(256)).to_numpy().reshape(16, 16)
            im = ax.imshow(values, vmin=0, vmax=maps.max(), cmap="magma")
            ax.set_title(f"{k}  {12*depth}-{12*depth+11}")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, cax=fig.add_axes([0.90, 0.16, 0.015, 0.63]), label="Relative L2")
    finish(
        fig,
        7,
        f"One pair {pid}   •   mean over heads and 12 layers   •   blank cells contain padding",
        False,
    )

    regions = pd.read_csv(folder / "region_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, c in zip(axes, "AB"):
        sub = regions[regions.condition == c]
        vals = [
            sub[(sub.kv_type == k) & (sub.area == area)].relative_l2_mean
            for k in "KV"
            for area in ("static", "changed")
        ]
        ax.boxplot(
            vals, tick_labels=["K static", "K changed", "V static", "V changed"], showfliers=True
        )
        ax.set(title=LABEL[c], ylabel="Relative L2")
    finish(
        fig,
        8,
        f"{n} backgrounds   •   distribution of pair-region means   •   mask coverage 0 vs >10%",
    )

    scan = pd.read_csv(folder / "reuse_threshold_scan.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, c in zip(axes.flat, "ABCD"):
        table = scan[scan.condition == c].pivot_table(
            index="tau", columns="limit", values="layer_token_ratio"
        )
        ax.imshow(table, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set(
            xticks=range(len(table.columns)),
            xticklabels=table.columns,
            yticks=range(len(table)),
            yticklabels=table.index,
            title=LABEL[c],
            xlabel="Maximum relative L2",
            ylabel="Minimum cosine",
        )
        for (i, j), v in np.ndenumerate(table.to_numpy()):
            ax.text(
                j, i, f"{v:.1%}", ha="center", va="center", color="white" if v > 0.55 else "#16293d"
            )
    finish(fig, 9, f"{n} backgrounds   •   mean candidate layer-token fraction across levels")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, k in zip(axes, "KV"):
        for c in ("same", "A", "B", "C", "D", "cross"):
            values = np.sort(df[(df.condition == c) & (df.kv_type == k)].relative_l2_mean)
            ax.step(
                np.r_[values[0], values],
                np.arange(len(values) + 1) / len(values),
                where="post",
                label=LABEL[c],
            )
        ax.set(title=k, xlabel="Mean relative L2", ylabel="Cumulative fraction")
        ax.legend(fontsize=8)
    finish(
        fig,
        10,
        f"{len(df)//2} pairs from {n} backgrounds   •   pair means over valid tokens, heads and layers",
    )
