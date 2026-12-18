"""FP32 vector metrics, computed over arrays [layer, head, position, feature]."""

import numpy as np
import torch

EPS = 1e-12


def energies(x):
    return np.einsum("...d,...d->...", x, x)


def compare(a, b, floor):
    if a.shape != b.shape or not a.shape[-2]:
        raise ValueError("No aligned pairs")
    aa, bb = energies(a), energies(b)
    ab = np.einsum("...d,...d->...", a, b)
    err = energies(a - b)
    norm_a, norm_b = np.sqrt(aa), np.sqrt(bb)
    good = np.minimum(norm_a, norm_b) >= np.asarray(floor)[..., None] * np.sqrt(
        a.shape[-1]
    )
    cos = np.divide(ab, norm_a * norm_b, where=good, out=np.full_like(ab, np.nan)).clip(
        -1, 1
    )
    dist = np.sqrt(err) / (np.sqrt((aa + bb) * 0.5) + EPS)
    ratio = np.log((norm_a + EPS) / (norm_b + EPS))
    return dict(
        offset_cos=cos,
        offset_dist=dist,
        norm_ratio=ratio,
        error_sq=err,
        aa=aa,
        bb=bb,
        ab=ab,
    )


def recovery(error, truth):
    return 1 - error / truth if truth > 0 else np.nan


def evaluate(src, target, pred):
    delta = target - src
    residual = pred - delta
    energy = lambda x: float(energies(x).sum(dtype=np.float64))
    num, den = energy(residual), energy(delta)
    cache = energy(target)
    written = torch.from_numpy(src + pred).bfloat16().float().numpy()
    return dict(
        error_sq=num,
        truth_sq=den,
        G=recovery(num, den),
        offset_error=np.sqrt(num) / (np.sqrt(den) + EPS),
        cache_error=np.sqrt(num) / (np.sqrt(cache) + EPS),
        writeback_error=np.sqrt(energy(written - target)) / (np.sqrt(cache) + EPS),
        absolute_error=np.sqrt(num),
    )
