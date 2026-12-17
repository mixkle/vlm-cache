"""Pairwise CPU analysis. The largest in-memory units are frame tensors and one pair's metrics."""
import json


import numpy as np
import pandas as pd
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from vlm_cache.cache import load_visual_cache, validate_pair_alignment
from vlm_cache.config import CFG, DATA, OUT, RUN, fingerprint
from vlm_cache.image_metrics import measure
from vlm_cache.kv_metrics import compare, summary, candidate_mask, ratios
from vlm_cache.stats import analyze


def read(name):
    return np.asarray(Image.open(DATA / f"{name}.png"))


def token_table(pair, kind, values, patch, grid):
    layer, head, token = np.indices(values["cosine"].shape, dtype=np.int16).reshape(3, -1)
    data = dict(
        pair_id=np.repeat(pair, len(token)),
        kv_type=np.repeat(kind, len(token)),
        layer=layer,
        head=head,
        token_idx=token,
        row=token // grid[1],
        col=token % grid[1],
    )
    data.update({key: v[token] for key, v in patch.items()})
    data.update({key: v.ravel() for key, v in values.items()})
    return pa.table(data)


def main():
    folder = OUT / "metrics"
    folder.mkdir(exist_ok=True, parents=True)
    frames = pd.read_csv(OUT / "manifests/frames.csv").set_index("frame_id")
    pairs = pd.read_csv(OUT / "manifests/pairs.csv")
    manifest = json.loads((RUN / "e0/passed.json").read_text())
    if manifest["fingerprint"] != fingerprint():
        raise RuntimeError("E0 fingerprint changed")
    writer = None
    summary_rows, layer_rows, images, scans, regions = [], [], [], [], []
    detail = folder / "kv_token_metrics.parquet"
    try:
        for i, row in enumerate(pairs.itertuples()):
            pid = row.pair_id
            ident = dict(
                pair_id=pid, background=row.background, condition=row.condition, level=row.level
            )
            a, b = row.frame_a, row.frame_b
            (ca, ma), (cb, mb) = [
                load_visual_cache(
                    RUN / "cache" / f"{f}.safetensors",
                    dict(**manifest, frame_id=f, image_sha256=frames.loc[f, "sha256"]),
                )
                for f in (a, b)
            ]
            validate_pair_alignment(ma, mb)
            valid = read(a.split("_")[0] + "_valid") & read(b.split("_")[0] + "_valid")
            gt = row.condition in list("ABCD")
            img, patch = measure(
                read(a),
                read(b),
                valid,
                read(pid + "_mask") if gt else None,
                read(pid + "_border") if gt else np.zeros_like(valid),
                ma["grid"],
            )
            good = patch["valid"]
            if not good.any():
                raise ValueError(f"No valid tokens for {pid}")
            images.append(dict(**ident, **img, valid_tokens=good.sum()))
            metrics = {kind: compare(ca[kind], cb[kind]) for kind in ("K", "V")}
            primary = candidate_mask(metrics, *CFG["primary"])
            for tau in CFG["cosine_thresholds"]:
                for limit in CFG["relative_l2_thresholds"]:
                    mask = candidate_mask(metrics, tau, limit)
                    scans.append(dict(**ident, tau=tau, limit=limit, **ratios(mask, good)))
            for kind, m in metrics.items():
                table = token_table(pid, kind, m, patch, ma["grid"])
                if writer is None:
                    writer = pq.ParquetWriter(
                        detail.with_suffix(".part"), table.schema, compression="zstd"
                    )
                writer.write_table(table)
                for scope, keep in (("valid", good), ("all", np.ones_like(good))):
                    summary_rows.append(
                        dict(
                            **ident,
                            kv_type=kind,
                            scope=scope,
                            **summary(m, keep),
                            **ratios(primary, keep),
                        )
                    )
                layer_rows.append(
                    pd.DataFrame(
                        dict(
                            **ident,
                            kv_type=kind,
                            layer=np.arange(len(primary)),
                            **summary(m, good, True),
                            layer_token_ratio=primary[:, good].mean(1),
                        )
                    )
                )
                frac = patch["changed_fraction"]
                for area, select in (
                    ("changed", frac > 0.1),
                    ("static", frac == 0),
                    ("mixed", (frac > 0) & (frac <= 0.1)),
                    ("border", patch["border_fraction"] > 0),
                    ("no_border", patch["border_fraction"] == 0),
                ):
                    keep = good & select
                    if keep.any():
                        regions.append(
                            dict(
                                **ident,
                                kv_type=kind,
                                area=area,
                                n_tokens=keep.sum(),
                                **summary(m, keep),
                            )
                        )
            if i % 10 == 0:
                print(f"Analyzed {i+1}/{len(pairs)}")
    finally:
        if writer:
            writer.close()
    detail.with_suffix(".part").replace(detail)
    for name, data in [
        ("image_metrics", images),
        ("kv_pair_metrics", summary_rows),
        ("reuse_threshold_scan", scans),
        ("region_metrics", regions),
        ("kv_layer_metrics", pd.concat(layer_rows)),
    ]:
        pd.DataFrame(data).to_csv(folder / f"{name}.csv", index=False)
    assert pq.ParquetFile(detail).metadata.num_rows == len(pairs) * 36 * 2 * 256 * 2
    analyze(folder)
    print("Finished", len(pairs), "pairs")


if __name__ == "__main__":
    main()
