"""Use only E1 and E2 offline measurements. Never forward the model here."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import distance_transform_edt
from vlm_cache.temporal import P, RUN, E2, E3, prerequisites, begin, finish
from vlm_cache.prediction import Calibration, rho, evaluate
from vlm_cache.e3_report import report


def pair_index():
    frames = []
    for name, root in [("E1", RUN / "full"), ("E2", E2)]:
        data = pd.read_csv(
            root / "metrics" / ("image_metrics.csv" if name == "E1" else "kv_pair_metrics.csv")
        )
        data["row_group"] = np.arange(len(data)) * 2
        if name == "E1":
            data = data[data.condition.isin(list("ABCD"))].copy()
            data["scene"] = data.background.astype(str)
            data["split"] = np.where(data.background.isin(P["e1_test"]), "test", "calibration")
        else:
            data = data[data.condition == "temporal"].copy()
            data["scene"] = data.sequence_id
        data["dataset"] = name
        frames.append(
            data[["dataset", "row_group", "pair_id", "scene", "split", "condition", "ssim"]]
        )
    return pd.concat(frames, ignore_index=True)


def read(source, row):
    cols = [
        "pair_id",
        "kv_type",
        "valid",
        "layer",
        "head",
        "token_idx",
        "patch_mae",
        "changed_fraction",
        "relative_l2",
        "cosine",
    ]
    t = source.read_row_groups([row.row_group, row.row_group + 1], columns=cols, use_threads=False)
    assert (
        t.num_rows == 36 * 256 * 4
        and t["pair_id"][0].as_py() == row.pair_id
        and t["pair_id"][-1].as_py() == row.pair_id
    )
    assert [t["kv_type"][i * 36 * 2 * 256].as_py() for i in range(2)] == ["K", "V"]

    def arr(key):
        return t[key].to_numpy().reshape(2, 36, 2, 256)

    assert np.all(arr("layer") == np.arange(36)[None, :, None, None])
    assert np.all(arr("head") == np.arange(2)[None, None, :, None])
    assert np.all(arr("token_idx") == np.arange(256))
    valid = arr("valid")[0, 0, 0]
    patch = arr("patch_mae")[0, 0, 0, valid]
    change = arr("changed_fraction")[0, 0, 0, valid]
    return valid, patch, change, arr("relative_l2")[..., valid], arr("cosine")[..., valid]


def spatial(info, valid, patch, change, rel):
    rows = []
    for cut in (0.05, 0.10, 0.20):
        active = change > cut
        for label, select in [
            ("changed", active),
            ("static", change == 0),
            ("mixed", (change > 0) & ~active),
        ]:
            if select.any():
                k, v = rel[..., select].mean(axis=(1, 2, 3))
                rows.append(
                    dict(**info, mask_threshold=cut, region=label, n=int(select.sum()), K=k, V=v)
                )
    distance = []
    if np.any(change > 0.1):
        active = np.zeros(256, bool)
        active[valid] = change > 0.1
        dist = np.floor(distance_transform_edt(~active.reshape(16, 16))).astype(int).ravel()[valid]
        for d in np.unique(dist):
            k, v = rel[..., dist == d].mean(axis=(1, 2, 3))
            distance.append(dict(**info, distance=d, n=int((dist == d).sum()), K=k, V=v))
    corr = dict(**info, K=rho(patch, rel[0].mean((0, 1))), V=rho(patch, rel[1].mean((0, 1))))
    return rows, distance, corr


def main():
    prerequisites("full", "e2")
    begin(E3)
    metrics = E3 / "metrics"
    metrics.mkdir(exist_ok=True)
    index = pair_index()
    assert index.groupby(["dataset", "scene"]).split.nunique().max() == 1
    assert len(index) == 1230 and (index.split == "test").sum() == 410
    index.to_csv(metrics / "split.csv", index=False)
    regions, distances, corr, heads, predictions = [], [], [], [], []
    examples = {}
    rng = np.random.default_rng(P["seed"])
    for dataset, root in [("E1", RUN / "full"), ("E2", E2)]:
        subset = index[index.dataset == dataset]
        example = (
            "7574_A_0.1"
            if dataset == "E1"
            else subset.iloc[(subset.ssim - subset.ssim.median()).abs().argmin()].pair_id
        )
        source = pq.ParquetFile(root / "metrics/kv_token_metrics.parquet")
        fit = Calibration()
        for part in ["calibration", "test"]:
            for row in subset[subset.split == part].itertuples():
                valid, patch, change, rel, cos = read(source, row)
                error = rel.max(axis=(0, 2))
                info = dict(
                    dataset=dataset,
                    scene=row.scene,
                    pair_id=row.pair_id,
                    condition=row.condition,
                    split=part,
                )
                if row.pair_id == example:
                    maps = np.full((2, 36, 256), np.nan)
                    maps[:, :, valid] = rel.mean(2)
                    examples[dataset] = (example, maps)
                means = rel.mean(-1)
                sims = cos.mean(-1)
                for k, kind in enumerate("KV"):
                    for h in range(2):
                        heads.append(
                            pd.DataFrame(
                                {
                                    **info,
                                    "kv_type": kind,
                                    "head": h,
                                    "layer": np.arange(36),
                                    "relative_l2": means[k, :, h],
                                    "cosine": sims[k, :, h],
                                }
                            )
                        )
                rows, dist, local = spatial(info, valid, patch, change, rel)
                regions.extend(rows)
                distances.extend(dist)
                corr.append(local)
                if part == "calibration":
                    fit.observe(patch, row.ssim, error)
                    continue
                layer, lookup = fit.predict(patch, row.ssim)
                scores = dict(
                    random=rng.random(error.shape),
                    patch=np.broadcast_to(patch, error.shape),
                    layer=layer,
                    combined=lookup,
                    oracle=error,
                )
                for result in evaluate(
                    scores, error, change == 0, rng, P["high_error"], P["update"]
                ):
                    predictions.append({**info, **result})
            if part == "calibration":
                layer, bins = fit.rates()
                pd.DataFrame(
                    dict(
                        layer=np.repeat(np.arange(36), 36),
                        ssim_bin=np.tile(np.repeat(np.arange(6), 6), 36),
                        patch_bin=np.tile(np.arange(6), 216),
                        count=fit.count,
                        high=fit.high,
                        rate=bins,
                        layer_rate=np.repeat(layer, 36),
                    )
                ).to_csv(metrics / f"{dataset}_calibration.csv", index=False)
            print(dataset, part, "complete")
    df = pd.DataFrame(predictions)
    assert len(df) == 410 * 5 * 3 * 3
    df.to_csv(metrics / "prediction_pairs.csv", index=False)
    profile = pd.concat(heads, ignore_index=True)
    by_scene = profile.groupby(["dataset", "scene", "kv_type", "layer", "head"])[
        ["relative_l2", "cosine"]
    ].mean()
    by_scene.to_csv(metrics / "layer_head_scene.csv")
    profile = by_scene.groupby(["dataset", "kv_type", "layer", "head"]).mean().reset_index()
    profile.to_csv(metrics / "layer_head.csv", index=False)
    for name, rows in [("regions", regions), ("distance", distances), ("patch_correlation", corr)]:
        pd.DataFrame(rows).to_csv(metrics / f"{name}.csv", index=False)
    report(df, profile, examples)
    finish(E3, n_pairs=len(index), n_test=int((index.split == "test").sum()))
    print("E3 complete")


if __name__ == "__main__":
    main()
