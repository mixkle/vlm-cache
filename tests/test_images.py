import numpy as np
from vlm_cache.image_metrics import measure
from vlm_cache.stats import bootstrap


def test_pixels():
    a = np.full((56, 56, 3), 100, dtype=np.uint8)
    b = a.copy()
    valid = np.ones(a.shape[:2], bool)
    valid[:4] = False
    border = np.zeros_like(valid)
    b[:4] = 0
    im, patches = measure(a, b, valid, None, border, (2, 2))
    assert im["ssim"] == 1 and np.isinf(im["psnr"])
    assert patches["valid"].tolist() == [False, False, True, True]
    b[28:, 28:] += 10
    im, patches = measure(a, b, valid, None, border, (2, 2))
    assert im["changed_ratio_10"] == 0 and im["changed_ratio_5"] > 0
    assert np.isclose(patches["patch_mae"][-1], 10 / 255)


def test_cluster_sampling():
    assert bootstrap([1.0, 1.0, 1.0]) == (1.0, 1.0, 1.0)
    assert bootstrap([3, 1, 6]) == bootstrap([3, 1, 6])
