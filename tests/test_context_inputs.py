import json
from itertools import combinations

import numpy as np
import pytest
import torch

from vlm_cache.context_cache import check_alignment, embedding_check, expected_pairs
from vlm_cache.context_data import generate_frames
from vlm_cache.context_prompts import PROMPTS, check_contexts, relation
from vlm_cache.context_review import check_images, validate_review
from vlm_cache.offset_prediction import context_folds


def records():
    output = {}
    for i, r in enumerate(map(json.loads, PROMPTS.read_text().splitlines())):
        c = r["context_id"]
        h, v = map(int, c[1:].split(".")) if c.startswith("H") else (0, 0)
        ids = [i] * 32
        output[c] = dict(
            **r,
            intent=h,
            version=v,
            axis=(h + 1) // 2,
            start=1,
            prefix_len=34,
            token_ids=ids,
            input_ids=[0] + ids + [151652] + [151655] * 256 + [151653],
        )
    return output


def test_context_boundaries():
    data = list(records().values())
    check_contexts(data)
    data[-1]["input_ids"][0] = 100
    with pytest.raises(ValueError):
        check_contexts(data)
    data[-1]["token_ids"].pop()
    with pytest.raises(ValueError):
        check_contexts(data)


def test_alignment():
    a = dict(
        input_ids=[[1, 2, 3, 4, 5, 6]],
        visual_idx=[3],
        position_ids=[[[0, 1, 2, 3, 4, 5]]],
        grid=[1, 1],
        rope_delta=0,
        dtype="bf16",
        fingerprint="x",
        attention_mask=[[1] * 6],
        image_grid_thw=[[1, 2, 2]],
    )
    check_alignment(a, dict(a, input_ids=[[1, 7, 3, 4, 5, 6]]), 1)
    check_alignment(a, dict(a, input_ids=[[1, 2, 3, 4, 5, 7]]), 1, True)
    for key in [
        "position_ids",
        "attention_mask",
        "visual_idx",
        "grid",
        "image_grid_thw",
        "input_ids",
    ]:
        with pytest.raises(ValueError):
            check_alignment(a, dict(a, **{key: [[9] * 6]}), 1)
    with pytest.raises(ValueError):
        embedding_check(torch.ones(5), torch.zeros(5))


def test_human_review_gate():
    data = [dict(source_id="a")]
    ctx = [dict(context_id="P0")]
    approval = dict(
        reviewed=True,
        digest="x",
        labels={"a": dict(people=True, vehicles=False)},
        contexts=["P0"],
    )
    validate_review(approval, data, ctx, "x")
    for change in [
        dict(reviewed=False),
        dict(digest="y"),
        dict(contexts=[]),
        dict(labels={}),
    ]:
        with pytest.raises(ValueError):
            validate_review(dict(approval, **change), data, ctx, "x")


def test_no_source_leakage():
    with pytest.raises(ValueError, match="leakage"):
        check_images(
            [],
            dict(
                train=list(range(24)), val=list(range(24, 36)), test=list(range(35, 47))
            ),
        )


def test_hidden_axes_and_counts():
    ctx = records()
    pairs = [
        relation(a, b)
        for a, b in combinations(ctx.values(), 2)
        if a["intent"] and b["intent"]
    ]
    assert [pairs.count(x) for x in ["same", "opposite", "unrelated"]] == [24, 36, 216]
    for split in ["val", "test"]:
        for exp, fold, target, known in context_folds(ctx, split):
            assert target not in known
            if exp == "rewrite":
                assert ctx[target]["version"] == (2 if split == "val" else 3)
                assert all(ctx[k]["version"] < ctx[target]["version"] for k in known)
            else:
                assert all(
                    ctx[k]["axis"] not in (fold, ctx[target]["axis"]) for k in known
                )
                assert (ctx[target]["axis"] == fold) == (split == "test")
    frames = {
        i: dict(split="test" if i < 12 else "train", transform="base")
        for i in range(72)
    }
    assert len(expected_pairs("full", frames, ctx)) == 1812


def test_perturbations_preserve_padding():
    arr = np.full((448, 448, 3), 180, dtype=np.uint8)
    valid = np.zeros((448, 448), bool)
    valid[72:375] = True
    group = dict(generate_frames(arr, valid))
    assert len(group) == 3
    for x in group.values():
        assert np.array_equal(x[~valid], arr[~valid])
    assert (group["brightness90"][valid] == 162).all()
