"""Independent causal comparisons. Runs exclusively behind the GPU selector."""

from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np
import torch
import pandas as pd
from vlm_cache.cache import save_visual_cache
from vlm_cache.config import write_json
from vlm_cache.context_cache import (
    cohort,
    mask,
    check_alignment,
    relative,
    prefill,
    prepare_model,
    mark,
    path_for,
)
from vlm_cache.context_data import ROOT, CTX, table


def run():
    folder = ROOT / "c0"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "passed.json").unlink(missing_ok=True)
    frames, contexts = cohort("c0")
    model, proc = prepare_model()
    rows = []
    noises = {"K": [], "V": []}
    references = []

    def compare(tag, i, a, b, valid):
        for key in ("K", "V"):
            x, y = a[key].float()[:, :, valid], b[key].float()[:, :, valid]
            d = (x - y).square().mean(-1).sqrt()
            if tag == "A":
                noises[key].append(d)
            for l in range(len(x)):
                rows.append(
                    dict(
                        control=tag,
                        image_id=i,
                        kind=key,
                        layer=l,
                        relative=relative(x[l], y[l]),
                        rms=float(d[l].square().mean().sqrt()),
                        zero=float((d[l] == 0).float().mean()),
                    )
                )

    for i in [i for i, r in frames.items() if r["transform"] == "base"][:4]:
        row = frames[i]
        valid = mask(row)

        def call(c="P0", suffix=None):
            return prefill(model, proc, row, contexts[c], suffix)

        replicas = [call() for _ in range(3)]
        base, ref, emb = replicas[0]

        def align(meta, tail=False):
            check_alignment(ref, meta, contexts["P0"]["start"], tail)

        for a, b in combinations(replicas, 2):
            align(b[1])
            compare("A", i, a[0], b[0], valid)
        other, meta, _ = call(suffix="Explain the scene.")
        align(meta, True)
        compare("B", i, base, other, valid)
        ref_h = None
        for c in ("H1.1", "H1.2", "H2.1", "H3.1", "H1.1"):
            cache, meta, vis = call(c)
            align(meta)
            rows.append(
                dict(
                    control="D",
                    image_id=i,
                    kind="embedding",
                    layer=-1,
                    relative=relative(emb, vis),
                    rms=float((emb.float() - vis.float()).square().mean().sqrt()),
                    zero=float((emb == vis).float().mean()),
                )
            )
            if c == "H1.1" and ref_h is not None:
                compare("repeat_H1", i, ref_h, cache, valid)
                save_visual_cache(cache, meta, path_for("c0", i, c))
                save_visual_cache(
                    replicas[1][0], replicas[1][1], path_for("c0", i, "P0")
                )
            else:
                compare("C_" + c, i, ref_h if ref_h is not None else base, cache, valid)
                if c == "H1.1":
                    ref_h = cache
        for a, m, v in references:
            align(m)
            compare("E", i, a, base, valid & v)
        references.append((base, ref, valid))
    table(folder / "c0_repeat_metrics.csv", rows)
    df = pd.DataFrame(rows)
    stats = {}
    ok = True
    for (tag, kind), g in df.groupby(["control", "kind"]):
        p = float(g.relative.quantile(0.95))
        stats[tag + "_" + kind] = dict(
            max=float(g.relative.max()), p95=p, zero=float(g.zero.mean())
        )
        if tag in ("A", "B", "D"):
            ok &= (
                p <= CTX["tolerance"]
                and float(g.groupby("layer").relative.median().max())
                <= CTX["tolerance"]
            )
        if tag == "E":
            ok &= float(g.relative.median()) > 0
    floor = {
        key: torch.quantile(torch.cat(data, dim=2), 0.99, dim=2)
        .clamp_min(CTX["noise_floor"])
        .tolist()
        for key, data in noises.items()
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for key, ax in zip(("K", "V"), axes):
        df[df.kind == key].groupby(["layer", "control"]).relative.mean().unstack().plot(
            ax=ax, title=key, logy=False
        )
        ax.set_yscale("symlog", linthresh=1e-6)
    fig.tight_layout()
    fig.savefig(folder / "fig_c0_layer_offset.png", dpi=155)
    write_json(
        folder / "c0_checks.json", dict(passed=bool(ok), summary=stats, noise=floor)
    )
    (folder / "report.md").write_text(
        "# C0 因果验证\n\n"
        + ("通过" if ok else "未通过，停止实验并调查数值差异")
        + "。相对误差 P95 门限为 0.001。\n\n|条件|P95|最大值|零误差比例|\n|---|---:|---:|---:|\n"
        + "".join(
            f"|{k}|{v['p95']:.5g}|{v['max']:.5g}|{v['zero']:.3%}|\n"
            for k, v in stats.items()
        )
        + "\n![相对误差](fig_c0_layer_offset.png)\n"
    )
    if not ok:
        raise ValueError("C0 failed")
    mark("c0", noise=floor)


if __name__ == "__main__":
    run()
