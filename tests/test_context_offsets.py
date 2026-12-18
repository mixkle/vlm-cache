import numpy as np
import pandas as pd
import pytest

from vlm_cache.offset_metrics import compare, evaluate
from vlm_cache.offset_prediction import blend, weights
from vlm_cache.offset_statistics import matched_effects, pair_rho


def test_norms_and_zero():
    a = np.ones((2, 1, 2, 3), np.float32)
    zero = np.zeros_like(a)
    floor = np.full((2, 1), 1e-6)
    p = compare(a, 2 * a, floor)
    q = compare(2 * a, a, floor)
    assert np.allclose(p["offset_cos"], 1)
    assert np.allclose(p["offset_dist"], np.sqrt(2 / 5))
    assert np.allclose(p["offset_dist"], q["offset_dist"])
    assert np.allclose(p["norm_ratio"], -q["norm_ratio"])
    assert np.isnan(compare(a, zero, floor)["offset_cos"]).all()
    assert np.isnan(evaluate(a, a, zero)["G"])
    assert evaluate(a, 2 * a, zero)["G"] == 0
    assert evaluate(a, 2 * a, a)["G"] == 1
    assert evaluate(a, 2 * a, -a)["G"] == -3
    assert evaluate(a, a, a)["absolute_error"] > 0
    with pytest.raises(ValueError):
        compare(a[:, :, :0], a[:, :, :0], floor)


def test_invalid_anchors():
    w = weights(
        np.array([[1, 1], [0.8, 0.9]]),
        np.array([[False, False], [True, False]]),
        1,
        0.1,
    )
    assert np.array_equal(w, [[0, 0], [1, 0]])
    anchors = np.ones((2, 2, 1, 2, 3), np.float32)
    p = blend(anchors, w, anchors.shape[1:])
    assert np.all(p[:, :, 1] == 0)


def test_cluster_stat():
    df = pd.DataFrame(
        dict(
            source_a=["a", "a", "b"],
            source_b=["b", "c", "c"],
            context_dst=["h"] * 3,
            offset_dist=[0, 2, 2],
            visual_distance=[0, 3, 3],
        )
    )
    val, draws, n, _ = pair_rho(df)
    assert val == pytest.approx(1) and n == 3
    assert np.nanmedian(draws) == pytest.approx(1)
    df = pd.DataFrame(
        dict(
            source_id=["a"] * 3,
            axis=[1] * 3,
            relation=["same", "opposite", "opposite"],
            lexical_sim=[0.24, 0.27, 0.71],
            offset_dist=[0.1, 0.2, 0.7],
        )
    )
    assert matched_effects(df).effect.tolist() == pytest.approx([0.1])
