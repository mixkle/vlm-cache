"""All reductions start with float32 vectors. Axis order is layer, KV head, token."""
import numpy as np

EPS = 1e-8


def compare(a, b):
    x, y = a.float().numpy(), b.float().numpy()
    if x.shape != y.shape or x.ndim != 4:
        raise ValueError("Expected aligned layer/head/token/dim tensors")
    old, cur = (np.linalg.norm(t, axis=-1) for t in (x, y))
    error = np.linalg.norm(y - x, axis=-1)
    zero = (old <= EPS) | (cur <= EPS)
    cosine = np.einsum("...d,...d->...", x, y) / (old * cur + EPS)
    cosine[zero] = np.nan
    return dict(
        cosine=np.clip(cosine, -1, 1),
        relative_l2=error / (cur + EPS),
        rmse=error / np.float32(np.sqrt(x.shape[-1])),
        norm_ratio=old / (cur + EPS),
        near_zero=zero,
        err_norm=error,
        cur_norm=cur,
    )


def summary(m, mask=None, per_layer=False):
    def select(key):
        v = m[key]
        return v if mask is None else v[..., mask]

    axes = (1, 2) if per_layer else None
    cos, err = select("cosine"), select("relative_l2")
    result = {}
    for key in ("cosine", "relative_l2", "rmse", "norm_ratio"):
        a = select(key)
        result[key + "_mean"] = np.nanmean(a, axis=axes)
        result[key + "_median"] = np.nanmedian(a, axis=axes)
    result["cosine_p10"] = np.nanpercentile(cos, 10, axis=axes)
    result["relative_l2_p90"], result["relative_l2_p95"] = np.percentile(err, [90, 95], axis=axes)
    result["near_zero_count"] = select("near_zero").sum(axis=axes)
    result["frobenius_rel_error"] = np.sqrt(np.sum(select("err_norm") ** 2, axis=axes)) / (
        np.sqrt(np.sum(select("cur_norm") ** 2, axis=axes)) + EPS
    )
    return result


def candidate_mask(metrics, tau, limit):
    return np.logical_and.reduce(
        [
            ((m["cosine"] >= tau) & (m["relative_l2"] <= limit) & ~m["near_zero"]).all(axis=1)
            for m in (metrics["K"], metrics["V"])
        ]
    )


def ratios(candidate, valid):
    good = candidate[:, valid]
    return dict(layer_token_ratio=good.mean(), whole_token_ratio=good.all(axis=0).mean())
