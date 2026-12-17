import numpy as np
import pytest
import torch
from PIL import Image

from vlm_cache import gpu
from vlm_cache.cache import ALIGN, load_visual_cache, save_visual_cache, validate_pair_alignment
from vlm_cache.dataset import controls
from vlm_cache.kv_metrics import compare, candidate_mask, ratios, summary
from vlm_cache.transforms import letterbox, variants


def test_known_metrics():
    a = torch.ones(2, 2, 4, 8, dtype=torch.bfloat16)
    same = compare(a, a)
    assert np.allclose(same["cosine"], 1) and not same["relative_l2"].any()
    scale = compare(a, 2 * a)
    assert np.allclose(scale["cosine"], 1) and np.allclose(scale["relative_l2"], 0.5)
    assert np.isclose(summary(scale)["frobenius_rel_error"], 0.5)
    assert np.isnan(compare(a * 0, a)["cosine"]).all()
    assert compare(a.float() * 1e-12, a)["near_zero"].all()


def test_joint_threshold():
    a = torch.ones(3, 2, 4, 8)
    b = a.clone()
    b[1, 1, 0] *= 2
    good = candidate_mask(dict(K=compare(a, a), V=compare(a, b)), 0.99, 0.10)
    assert good.sum() == 11
    assert ratios(good, np.ones(4, bool)) == dict(layer_token_ratio=11 / 12, whole_token_ratio=0.75)


@pytest.mark.parametrize("key", ALIGN)
def test_alignment(key):
    d = dict.fromkeys(ALIGN, 1)
    with pytest.raises(ValueError):
        validate_pair_alignment(d, {**d, key: 0})


def test_cache_roundtrip(tmp_path):
    file = tmp_path / "x.safetensors"
    a = torch.ones(2, 2, 4, 8)
    meta = dict(dtype=str(a.dtype), shape=list(a.shape), fingerprint="good")
    save_visual_cache({"K": a, "V": a.clone()}, meta, file)
    assert torch.equal(load_visual_cache(file, meta)[0]["V"], a)
    with pytest.raises(ValueError):
        load_visual_cache(file, {"fingerprint": "bad"})
    file.write_bytes(b"broken")
    with pytest.raises(ValueError):
        load_visual_cache(file)
    with pytest.raises(ValueError):
        save_visual_cache({"K": a * np.nan, "V": a}, meta, file)


def test_masks():
    a, valid = letterbox(Image.new("RGB", (640, 425), "white"))
    samples = list(variants(a, valid))
    assert len(samples) == 19
    obj = samples[0][3]
    for c, level, b, mask, border in samples:
        assert np.array_equal(a[~valid], b[~valid])
        if c == "A":
            assert abs(mask.sum() / valid.sum() - level) < 0.003
        if c == "B":
            shifted = np.roll(obj, level, axis=1)
            assert np.array_equal(obj | shifted, mask)
            assert np.array_equal(shifted, b[:, :, 1] == 38)
        if c == "D":
            assert border.sum() == valid.any(axis=1).sum() * level
    ids = list(range(12))
    assert controls(ids) == controls(ids)
    assert all(x != y for x, y in controls(ids).items())


def test_gpu(monkeypatch, capsys):
    cards = [dict(index=i, uuid=str(i), free=23000, util=0, processes=[123]) for i in range(4)]
    monkeypatch.setattr(gpu, "snapshot", lambda: cards)
    assert gpu.launch(["fail.py"]) == 75
    assert capsys.readouterr().out.count("uuid") == 4
    for c in cards:
        c["processes"] = []
    cards[0]["util"] = 10
    cards[2]["free"] = 24000
    cards[3]["free"] = 100
    assert [c["index"] for c in gpu.eligible(cards)] == [2, 1]


def test_layer_reductions_ignore_padding():
    old = torch.ones(2, 2, 3, 8)
    current = old.clone()
    current[1, :, :2, :] *= 2
    current[:, :, 2, :] *= 9
    metrics = compare(old, current)
    per_layer = summary(metrics, np.array([True, True, False]), per_layer=True)
    assert np.allclose(per_layer["relative_l2_mean"], [0, 0.5])
    assert np.allclose(per_layer["frobenius_rel_error"], [0, 0.5])


def test_cache_api_variants():
    from types import SimpleNamespace
    from vlm_cache.cache import layers_of

    pair = (torch.ones(1), torch.zeros(1))
    assert layers_of(SimpleNamespace(key_cache=[pair[0]], value_cache=[pair[1]]))[0] == pair
    assert (
        layers_of(SimpleNamespace(layers=[SimpleNamespace(keys=pair[0], values=pair[1])]))[0]
        == pair
    )
    assert layers_of(SimpleNamespace(to_legacy_cache=lambda: [pair]))[0] == pair
    with pytest.raises(TypeError):
        layers_of(object())


def test_gpu_recheck(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    initial = [dict(index=0, uuid="test", free=22000, util=0, processes=[])]
    states = iter([initial, [dict(initial[0], processes=[1234])]])
    monkeypatch.setattr(gpu, "snapshot", lambda: next(states))
    assert gpu.launch(["must-not-start.py"]) == 75
