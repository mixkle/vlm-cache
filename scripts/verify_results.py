"""Audit pair summaries against all saved head-level measurements without loading a GPU model."""
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from vlm_cache.config import CFG, RUN


def verify(stage):
    dest = RUN / stage
    mark = json.loads((dest / "passed.json").read_text())
    metrics = dest / "metrics"
    pairs = pd.read_csv(dest / "manifests/pairs.csv")
    frames = pd.read_csv(dest / "manifests/frames.csv").set_index("frame_id")
    assert len(pairs) == mark["n_pairs"] and len(frames) == mark["n_frames"]
    assert frames.index.is_unique and pairs.pair_id.is_unique
    assert set(frames.index) == set(pairs.frame_a) | set(pairs.frame_b)
    assert not (pairs.frame_a == pairs.frame_b).any()
    assert frames.n_img_tokens.eq(256).all()
    for link in re.findall(r"\]\(([^)]+)\)", (dest / "report.md").read_text()):
        assert (dest / link).is_file(), link
    summary = pd.read_csv(metrics / "kv_pair_metrics.csv")
    valid = summary[summary.scope == "valid"].set_index(["pair_id", "kv_type"])
    tau, limit = CFG["primary"]
    details = pq.ParquetFile(metrics / "kv_token_metrics.parquet")
    assert details.num_row_groups == 2 * len(pairs)
    for i, pid in enumerate(pairs.pair_id):
        # Read one K and one V row group. Recompute joint decisions using grouped rows.
        group = details.read_row_groups(
            [2 * i, 2 * i + 1],
            columns=[
                "pair_id",
                "kv_type",
                "layer",
                "token_idx",
                "head",
                "cosine",
                "relative_l2",
                "valid",
                "near_zero",
            ],
        ).to_pandas()
        assert group.pair_id.eq(pid).all()
        assert not group.duplicated(["kv_type", "layer", "token_idx", "head"]).any()
        g = group[group.valid]
        accept = (g.cosine >= tau) & (g.relative_l2 <= limit) & ~g.near_zero
        mask = accept.groupby([g.layer, g.token_idx]).all()
        whole = mask.groupby(level=1).all()
        for kind in "KV":
            ref = valid.loc[(pid, kind)]
            assert np.isclose(mask.mean(), ref.layer_token_ratio)
            assert np.isclose(whole.mean(), ref.whole_token_ratio)
            assert np.isclose(g[g.kv_type == kind].relative_l2.mean(), ref.relative_l2_mean)
    print(f"{stage}: {len(pairs)} pairs, {details.metadata.num_rows:,} rows verified")
    return valid[valid.condition != "cross"]


smoke = verify("smoke")
full = verify("full")
pd.testing.assert_frame_equal(smoke, full.loc[smoke.index])
print("All shared non-cross pairs match between smoke and full")
