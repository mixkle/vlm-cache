import numpy as np
import pytest
from vlm_cache.temporal import pairs_for, P
from vlm_cache.vqa import questions, overlay, reuse_mask
from vlm_cache.prediction import evaluate, average_precision, Calibration


def test_pairs():
    ids = {s: [f"{s}_{i}" for i in range(40)] for s in P["sequences"]}
    actual = pairs_for(ids)
    assert actual.equals(pairs_for(ids)) and actual.pair_id.is_unique
    assert actual[actual.condition == "temporal"].groupby("delta").size().tolist() == [
        234,
        228,
        216,
        192,
        144,
    ]
    assert (actual[actual.condition == "far"].delta >= 24).all()
    assert (actual.sequence_id != actual.sequence_b).equals(actual.condition == "cross")
    assert (actual.frame_a == actual.frame_b).equals(actual.condition == "same")
    assert actual.groupby("sequence_id").split.nunique().max() == 1


def test_scores():
    target = np.array([1, 0, 0, 1], bool)
    assert average_precision(target, np.array([0.9, 0.6, 0.4, 0.8])) == 1
    assert average_precision(target, np.ones(4)) == 0.5
    assert np.isnan(average_precision(np.ones(4, bool), np.arange(4)))
    errors = np.array([[0.05, 0.11, 0.4, 0.02]])
    rows = list(
        evaluate(
            {"oracle": errors},
            errors,
            np.ones(4, bool),
            np.random.default_rng(1),
            [0.10],
            [0.25, 0.50],
        )
    )
    assert rows[0]["recall"] == 0.5 and rows[0]["static_risk"] == pytest.approx(1 / 3)
    assert rows[1]["recall"] == 1 and rows[1]["static_risk"] == 0


def test_calibration():
    model = Calibration()
    x = np.array([0, 0.2])
    errors = np.tile(x, (36, 1))
    model.observe(x, 0.85, errors)
    layer, combined = model.predict(x, 0.85)
    assert layer.shape == combined.shape == (36, 2)
    assert np.all(layer == 0.5) and (combined[:, 0] < combined[:, 1]).all()


def test_question_labels():
    qs = list(questions())
    assert len(qs) == 48 and sum(q["changed_event"] for q in qs) == 24
    for q in qs:
        original = np.zeros((448, 448, 3), np.uint8)
        x = overlay(original, q["color_a"], q["side_a"])
        y = overlay(original, q["color_b"], q["side_b"], q["shift"])
        assert np.array_equal(x, y) == (q["event"] == "static")
        assert (q["history_answer"] != q["gt_answer"]) == q["changed_event"]
        assert q["option_" + q["gt_answer"]] in (q["color_b"], q["side_b"])


@pytest.mark.parametrize("unit", ["token", "layer_token"])
def test_masks(unit):
    score = np.broadcast_to(np.arange(256), (36, 256))
    mask = reuse_mask(score, 0.5, unit)
    assert mask[:, :128].all() and not mask[:, 128:].any()
    assert not reuse_mask(score, 0, unit).any() and reuse_mask(score, 1, unit).all()
    a = reuse_mask(score, 0.5, unit, 42)
    b = reuse_mask(score, 0.9, unit, 42)
    assert np.all(a <= b)
    assert (a == a[0]).all() == (unit == "token")
