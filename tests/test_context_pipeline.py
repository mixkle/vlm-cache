"""No model, network or human approval needed: in-memory two-layer stand-in."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vlm_cache import context_report
from vlm_cache.context_data import CTX
from vlm_cache.context_offsets import Study, analyze, unit
from vlm_cache.offset_prediction import predict


@pytest.mark.parametrize("stage", ["smoke", "full"])
def test_synthetic_pipeline(tmp_path, monkeypatch, stage):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(context_report, "ROOT", tmp_path)
    monkeypatch.setattr(context_report, "require", lambda *args: None)
    monkeypatch.setattr(context_report, "mark", lambda *args: None)
    monkeypatch.setitem(CTX, "bootstrap", 20)
    monkeypatch.setitem(CTX, "samples_per_image", 2)
    monkeypatch.setitem(CTX, "k", [1])
    monkeypatch.setitem(CTX, "temperature", [0.05])
    st = Study.__new__(Study)
    st.stage = stage
    st.folder = tmp_path / stage / "metrics"
    st.folder.mkdir(parents=True)
    st.noise = {k: np.full((2, 1), 1e-6) for k in "KV"}
    st.frames = {}
    st.emb = {}
    st.pooled = {}
    st.masks = {}
    st.contexts = {}
    st.semantic = {}
    rng = np.random.default_rng(42)
    for j in range(7 if stage == "smoke" else 8):
        i = f"i{j}"
        path = tmp_path / (i + ".png")
        Image.fromarray(rng.integers(0, 256, (448, 448, 3), dtype="uint8")).save(path)
        split = "train" if j < 3 else ("val" if j < 5 else "test")
        st.frames[i] = dict(
            path=path,
            split=split,
            source_id=i,
            transform="base",
            people=j % 2 == 0,
            vehicles=j % 3 == 0,
        )
        st.emb[i] = unit(rng.normal(size=(256, 4)).astype("float32"))
        st.pooled[i] = unit(st.emb[i].mean(0))
        st.masks[i] = np.array([True] * 5 + [False] * 251)
    st.natural = list(st.frames)
    st.tasks = []
    for h in range(1, 5 if stage == "smoke" else 9):
        for v in range(1, 3 if stage == "smoke" else 4):
            t = f"H{h}.{v}"
            st.contexts[t] = dict(
                intent=h, axis=(h + 1) // 2, version=v, token_ids=[0, v, 10 * h]
            )
            st.semantic[t] = unit(rng.normal(size=8))
            st.tasks.append(t)
    data = {
        (i, t): rng.normal(size=(2, 1, 256, 4)).astype("float32")
        for i in st.frames
        for t in st.tasks + ["P0", "P0_alt"]
    }
    st.read = lambda i, t, k, stage=None: data[i, t]
    for which in ["c1", "c2"]:
        analyze(st, which)
        predict(st, which).to_csv(st.folder / (which + "_prediction.csv"), index=False)
    pd.DataFrame([dict(image_id="test", prefill_ms=2)]).to_csv(
        st.folder / "cache_manifest.csv", index=False
    )
    (tmp_path / "c0").mkdir()
    (tmp_path / "c0/c0_checks.json").write_text(
        json.dumps(dict(passed=True, summary={}))
    )
    (tmp_path / "environment.json").write_text(
        json.dumps(
            {
                key: "fixture"
                for key in [
                    "gpu",
                    "torch",
                    "transformers",
                    "revision",
                    "semantic_revision",
                ]
            }
        )
    )
    context_report.report(stage)
    monkeypatch.setattr(context_report, "verify_caches", lambda stage: None)
    context_report.verify(stage)
    assert len(list((tmp_path / stage / "figures").glob("*.png"))) == 8
