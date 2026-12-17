"""Independent audits on real outputs. Runs on CPU only."""
import json
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from vlm_cache.temporal import E2, E3, E4, prerequisites, pairs_for
from vlm_cache.config import sha, CFG


def check_e2():
    frames = pd.read_csv(E2 / "manifests/frames.csv")
    pairs = pd.read_csv(E2 / "manifests/pairs.csv")
    mapping = {
        name: group.frame_id.tolist() for name, group in frames.groupby("sequence_id", sort=False)
    }
    expected = pairs_for(mapping)
    pd.testing.assert_frame_equal(expected, pairs)
    assert frames.frame_id.is_unique and len(frames) == 240
    for _, g in frames.groupby("sequence_id"):
        assert np.array_equal(np.diff(g.frame_index), np.ones(39))
    result = pd.read_csv(E2 / "metrics/kv_pair_metrics.csv")
    assert result.pair_id.equals(pairs.pair_id)
    pqfile = pq.ParquetFile(E2 / "metrics/kv_token_metrics.parquet")
    assert pqfile.metadata.num_rows == 1494 * 36 * 256 * 4
    tau, limit = CFG["primary"]
    for i, r in enumerate(result.itertuples()):
        part = pqfile.read_row_groups(
            [2 * i, 2 * i + 1],
            columns=["pair_id", "cosine", "relative_l2", "near_zero", "valid"],
            use_threads=False,
        )
        assert part["pair_id"][0].as_py() == r.pair_id and part["pair_id"][-1].as_py() == r.pair_id
        c, e, z, v = [
            part[key].to_numpy().reshape(2, 36, 2, 256)
            for key in ("cosine", "relative_l2", "near_zero", "valid")
        ]
        good = v[0, 0, 0]
        assert good.sum() == r.valid_tokens
        mask = ((c >= tau) & (e <= limit) & ~z).all((0, 2))[:, good]
        assert np.isclose(mask.mean(), r.layer_token_ratio) and np.isclose(
            mask.all(0).mean(), r.whole_token_ratio
        )
        for j, k in enumerate("KV"):
            assert np.isclose(e[j][..., good].mean(), getattr(r, k + "_relative_l2_mean"))
    print("E2:", len(result), "pairs and", pqfile.metadata.num_rows, "head records verified")


def check_e3():
    split = pd.read_csv(E3 / "metrics/split.csv")
    assert split.groupby(["dataset", "scene"]).split.nunique().eq(1).all()
    test = split[split.split == "test"]
    assert set(test[test.dataset == "E2"].scene) == {"office", "backdoor"}
    data = pd.read_csv(E3 / "metrics/prediction_pairs.csv")
    assert set(test.pair_id) == set(data.pair_id) and data.groupby("pair_id").size().eq(45).all()
    assert (data.static_wrong <= data.static_reused).all()
    ref = data[data.method == "oracle"]
    expect = np.minimum(ref.updated, ref.high) / ref.high
    np.testing.assert_allclose(expect, ref.recall, equal_nan=True)
    for f in ["layer", "combined", "patch", "random", "oracle"]:
        pivot = data[data.method == f].pivot(
            index=["pair_id", "threshold"], columns="update", values="recall"
        )
        assert (pivot.diff(axis=1).fillna(0) >= -1e-9).all().all()
    print(
        "E3:", len(data), "predictions; group isolation, nested budgets and oracle ceiling verified"
    )


def check_e4():
    qs = E4 / "manifests/questions.csv"
    assert json.loads((E4 / "manifests/frozen.json").read_text())["sha256"] == sha(qs)
    table = pd.read_csv(qs).set_index("question_id")
    df = pd.read_csv(E4 / "metrics/reuse_metrics.csv")
    assert len(df) == 2064 and df.groupby("question_id").size().eq(43).all()
    assert (table.loc[df.question_id].gt_answer.to_numpy() == df.gt_answer).all()
    assert ((df.p_A + df.p_B - 1).abs() < 2e-6).all()
    assert (np.where(df.p_A >= df.p_B, "A", "B") == df.reuse_answer).all()
    assert (df.correct == (df.reuse_answer == df.gt_answer)).all()
    assert df.loc[df.method == "exact", "agreement"].all()
    stale = df[df.method == "stale"]
    assert (stale.reuse_answer == stale.history_pred).all()
    for r in pd.read_csv(E4 / "metrics/summary.csv").itertuples():
        g = df[(df.unit == r.unit) & (df.method == r.method) & (df.ratio_target == r.target)]
        assert np.isclose(g.correct.mean(), r.acc) and np.isclose(
            g[g.changed_event].correct.mean(), r.changed_acc
        )
        assert len(g) == 48 * (3 if r.method == "random" else 1)
    print("E4: 48 frozen labels, option scores, controls and 2,064 trials verified")


if __name__ == "__main__":
    prerequisites("e0", "full", "e2", "e3", "e4")
    for stage in (E2, E3, E4):
        for link in re.findall(r"\]\(([^)]+)\)", (stage / "report.md").read_text()):
            if not link.startswith("https://"):
                assert (stage / link).is_file(), link
    check_e2()
    check_e3()
    check_e4()
