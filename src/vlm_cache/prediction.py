"""Calibration and evaluation at the layer-token level. High scores are updated first."""
import numpy as np
from scipy.stats import rankdata

PATCH_EDGES = [1 / 255, 3 / 255, 10 / 255, 30 / 255, 80 / 255]
GLOBAL_EDGES = [0.80, 0.90, 0.95, 0.98, 0.99]
LAYERS = 36


def bin_index(patch, ssim):
    idx = np.searchsorted(PATCH_EDGES, patch, side="right")
    band = np.searchsorted(GLOBAL_EDGES, ssim, side="right")
    return (np.arange(LAYERS)[:, None] * 6 + band) * 6 + idx


class Calibration:
    """Smoothed lookup table of P(maximum head error > .10) fitted on calibration scenes."""

    def __init__(self):
        self.count = np.zeros(36 * 6 * 6)
        self.high = np.zeros_like(self.count)

    def observe(self, patch, ssim, error):
        keys = bin_index(patch, ssim).ravel()
        self.count += np.bincount(keys, minlength=len(self.count))
        self.high += np.bincount(keys, weights=(error > 0.1).ravel(), minlength=len(self.high))

    def rates(self):
        count = self.count.reshape(36, -1).sum(1)
        layer = (self.high.reshape(36, -1).sum(1) + 1) / (count + 2)
        bins = (self.high + 32 * np.repeat(layer, 36)) / (self.count + 32)
        return layer, bins

    def predict(self, patch, ssim):
        layer, bins = self.rates()
        index = bin_index(patch, ssim)
        return np.broadcast_to(layer[:, None], index.shape), bins[index]


def average_precision(truth, score):
    # Integrate the stepwise PR curve at distinct scores (average precision).
    if not truth.any() or truth.all():
        return np.nan
    order = np.argsort(-score, kind="stable")
    ordered = score[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(order) - 1]
    tp = np.cumsum(truth[order])[ends]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / tp[-1])


def rho(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def evaluate(scores, error, static, rng, thresholds, budgets):
    target = error.ravel()
    static = np.broadcast_to(static, error.shape).ravel()
    tie = rng.permutation(len(target))
    for name, values in scores.items():
        s = values.ravel()
        # Break score ties without consulting labels. One order for all budgets.
        order = tie[np.argsort(-s[tie], kind="stable")]
        correlation = rho(s, target)
        for threshold in thresholds:
            high = target > threshold
            positives = int(high.sum())
            ap = average_precision(high, s)
            for fraction in budgets:
                updated = round(len(target) * fraction)
                idx = order[:updated]
                recalled = int(high[idx].sum())
                static_reused = static[order[updated:]]
                wrong = int((static_reused & high[order[updated:]]).sum())
                yield dict(
                    method=name,
                    update=fraction,
                    threshold=threshold,
                    high_rate=high.mean(),
                    recall=recalled / positives if positives else np.nan,
                    high=positives,
                    n_units=len(target),
                    updated=updated,
                    static_reused=int(static_reused.sum()),
                    static_wrong=wrong,
                    static_risk=wrong / static_reused.sum() if static_reused.any() else np.nan,
                    spearman=correlation,
                    pr_auc=ap,
                )
