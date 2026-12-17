"""Fixed synthetic two-choice questions. Labels are defined without consulting model outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from .temporal import E4, P, begin, prerequisites
from .transforms import letterbox
from .config import CFG, RUN, sha, write_json

VQA = Path("data/vqa") / RUN.name
RGB = {"red": (240, 18, 18), "blue": (12, 36, 245)}


def questions():
    for i, bg in enumerate(CFG["backgrounds"]):
        for j, event in enumerate(["static", "small_shift", "color_change", "side_change"]):
            color = ["red", "blue"][i % 2]
            side = ["left", "right"][(i // 2) % 2]
            new_color = ("red" if color == "blue" else "blue") if j == 2 else color
            new_side = ("left" if side == "right" else "right") if j == 3 else side
            if j in (0, 2):
                prompt = "What color is the solid square overlaid on the image?"
                options = ["red", "blue"]
                before, after = color, new_color
            else:
                prompt = "On which side of the image is the overlaid solid colored square?"
                options = ["left", "right"]
                before, after = side, new_side
            if (i // (2 if j in (0, 2) else 4) + j) % 2:
                options.reverse()
            question = f"{prompt} A. {options[0]} B. {options[1]}. Reply with only A or B."
            yield dict(
                question_id=f"{bg}_{event}",
                background=bg,
                event=event,
                changed_event=before != after,
                question=question,
                option_A=options[0],
                option_B=options[1],
                history_answer="AB"[options.index(before)],
                gt_answer="AB"[options.index(after)],
                color_a=color,
                color_b=new_color,
                side_a=side,
                side_b=new_side,
                shift=12 if j == 1 else 0,
            )


def overlay(image, color, side, shift=0):
    x = (112 if side == "left" else 336) + shift
    out = image.copy()
    out[182:266, x - 42 : x + 42] = RGB[color]
    return out


def prepare():
    prerequisites("e0", "full")
    begin(E4)
    VQA.mkdir(exist_ok=True, parents=True)
    items = []
    for q in questions():
        a, _ = letterbox(Image.open(f"data/raw/{q['background']:012d}.jpg"))
        for side in "ab":
            path = VQA / (q["question_id"] + "_" + side + ".png")
            pixels = overlay(
                a, q["color_" + side], q["side_" + side], q["shift"] if side == "b" else 0
            )
            Image.fromarray(pixels).save(path)
            q["image_" + side] = str(path)
            q["hash_" + side] = sha(path)
        items.append(q)
    frame = pd.DataFrame(items)
    assert len(items) == 48 and frame.changed_event.sum() == 24
    (E4 / "manifests").mkdir(exist_ok=True)
    manifest = E4 / "manifests/questions.csv"
    data = frame.to_csv(index=False).encode()
    if manifest.exists() and manifest.read_bytes() != data:
        raise ValueError("Question set changed: choose a separate RUN_ID")
    manifest.write_bytes(data)
    write_json(
        E4 / "manifests/frozen.json",
        dict(
            sha256=sha(manifest),
            count=len(items),
            ratios=P["reuse"],
            random_seeds=P["mask_seeds"],
            max_kl=P["split_max_kl"],
            max_relative_l2=P["split_max_relative_l2"],
        ),
    )
    print("Frozen", len(items), "questions", sha(manifest))


def reuse_mask(score, ratio, unit, seed=None):
    # K and V and every head share this selection. All 256 tokens participate.
    values = score.mean(0) if unit == "token" else score
    rng = np.random.default_rng(seed if seed is not None else P["seed"])
    order = rng.permutation(values.size)
    if seed is None:
        order = order[np.argsort(values.ravel()[order], kind="stable")]
    take = np.zeros(values.size, bool)
    take[order[: round(ratio * values.size)]] = True
    return np.broadcast_to(take.reshape(values.shape), score.shape).copy()
