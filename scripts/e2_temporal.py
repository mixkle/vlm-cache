"""Evaluate each pair against independently prefetched frame caches. Only one scene is kept hot."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from e1_controlled import token_table
from vlm_cache.cache import load_visual_cache, validate_pair_alignment
from vlm_cache.config import CFG, RUN, sha
from vlm_cache.image_metrics import measure
from vlm_cache.kv_metrics import candidate_mask, compare, summary, ratios
from vlm_cache.temporal import E2, FRAMES, P, prerequisites, finish
from vlm_cache.e2_report import report


def main():
    prerequisites("e0")
    (E2 / "passed.json").unlink(missing_ok=True)
    metrics = E2 / "metrics"
    metrics.mkdir(exist_ok=True)
    pairs = pd.read_csv(E2 / "manifests/pairs.csv")
    frames = pd.read_csv(E2 / "manifests/frames.csv").set_index("frame_id")
    e0 = json.loads((RUN / "e0/passed.json").read_text())

    @lru_cache(maxsize=50)
    def get(fid):
        image = FRAMES / f"{fid}.png"
        expected = dict(**e0, frame_id=fid, image_sha256=frames.loc[fid, "sha256"])
        if sha(image) != expected["image_sha256"]:
            raise ValueError(fid)
        c, m = load_visual_cache(RUN / "cache" / f"{fid}.safetensors", expected)
        return c, m, np.asarray(Image.open(image))

    @lru_cache(maxsize=6)
    def mask(seq):
        return np.asarray(Image.open(FRAMES / f"{seq}_valid.png"))

    rows, layers, scans = [], [], []
    writer = None
    dest = metrics / "kv_token_metrics.parquet"
    try:
        for i, pair in enumerate(pairs.itertuples()):
            a, ma, x = get(pair.frame_a)
            b, mb, y = get(pair.frame_b)
            validate_pair_alignment(ma, mb)
            valid = mask(pair.sequence_id) & mask(pair.sequence_b)
            img, patch = measure(x, y, valid, None, np.zeros_like(valid), ma["grid"])
            keep = patch["valid"]
            assert keep.any()
            values = {k: compare(a[k], b[k]) for k in "KV"}
            good = candidate_mask(values, *CFG["primary"])
            details = dict(
                pair_id=pair.pair_id,
                sequence_id=pair.sequence_id,
                condition=pair.condition,
                delta=pair.delta,
                split=pair.split,
            )
            row = {**details, **img, **ratios(good, keep), "valid_tokens": int(keep.sum())}
            for t in CFG["cosine_thresholds"]:
                for e in CFG["relative_l2_thresholds"]:
                    scans.append(
                        dict(
                            pair_id=pair.pair_id,
                            tau=t,
                            limit=e,
                            **ratios(candidate_mask(values, t, e), keep),
                        )
                    )
            for k, m in values.items():
                row.update({k + "_" + key: v for key, v in summary(m, keep).items()})
                layers.append(
                    pd.DataFrame(
                        dict(
                            **details,
                            kv_type=k,
                            layer=np.arange(len(good)),
                            layer_token_ratio=good[:, keep].mean(1),
                            **summary(m, keep, True),
                        )
                    )
                )
                table = token_table(pair.pair_id, k, m, patch, ma["grid"])
                if writer is None:
                    writer = pq.ParquetWriter(
                        dest.with_suffix(".part"), table.schema, compression="zstd"
                    )
                writer.write_table(table)
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"E2 {i+1}/{len(pairs)} pairs")
    finally:
        if writer:
            writer.close()
    dest.with_suffix(".part").replace(dest)
    assert pq.ParquetFile(dest).metadata.num_rows == len(pairs) * 36 * 256 * 4
    df = pd.DataFrame(rows)
    assert len(df) == 1494 and (df[df.condition == "same"].layer_token_ratio == 1).all()
    assert np.isfinite(df[["K_relative_l2_mean", "V_relative_l2_mean", "ssim"]]).all().all()
    df.to_csv(metrics / "kv_pair_metrics.csv", index=False)
    pd.concat(layers).to_csv(metrics / "kv_layer_metrics.csv", index=False)
    pd.DataFrame(scans).to_csv(metrics / "reuse_threshold_scan.csv", index=False)
    report(df)
    finish(
        E2,
        n_pairs=len(df),
        n_frames=len(frames),
        n_temporal=int((df.condition == "temporal").sum()),
    )
    print("E2 complete", E2)


if __name__ == "__main__":
    main()
