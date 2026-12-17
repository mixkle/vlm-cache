import numpy as np
from skimage.metrics import structural_similarity


def patches(a, grid):
    h, w = a.shape
    rows, cols = grid
    return (
        a.reshape(rows, h // rows, cols, w // cols).transpose(0, 2, 1, 3).reshape(rows * cols, -1)
    )


def measure(a, b, valid, changed, border, grid):
    x, y = a.astype(np.float32) / 255, b.astype(np.float32) / 255
    diff = np.abs(y - x).mean(axis=-1)
    # Integer comparison makes exact 10/255 boundaries reproducible.
    intensity = np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(axis=-1)
    if changed is None:
        changed = intensity > 30
    ys, xs = np.where(valid)
    sl = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    gray = np.array([0.299, 0.587, 0.114], np.float32)
    ssim = structural_similarity(x[sl] @ gray, y[sl] @ gray, data_range=1.0)
    mse = np.mean((y[valid] - x[valid]) ** 2)
    pair = dict(
        ssim=ssim,
        mae=diff[valid].mean(),
        psnr=np.inf if mse == 0 else -10 * np.log10(mse),
        identical=mse == 0,
        mask_ratio=changed[valid].mean(),
        border_ratio=border[valid].mean(),
        mae_no_border=diff[valid & ~border].mean(),
    )
    for threshold in (5, 10, 20):
        pair[f"changed_ratio_{threshold}"] = (intensity[valid] > 3 * threshold).mean()
    pixels = patches(valid, grid)
    count = pixels.sum(axis=1)

    def aggregate(values):
        return np.divide(
            (patches(values, grid) * pixels).sum(axis=1),
            count,
            out=np.full(len(count), np.nan, np.float32),
            where=count > 0,
        )

    patch = dict(
        valid=pixels.all(axis=1),
        valid_fraction=pixels.mean(axis=1),
        patch_mae=aggregate(diff),
        changed_fraction=aggregate(changed),
        border_fraction=aggregate(border),
        pixel_fraction=aggregate(intensity > 30),
    )
    return pair, patch
