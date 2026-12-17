import math

import numpy as np
from PIL import Image

from .config import CFG


def letterbox(image):
    s = CFG["size"]
    scale = s / max(image.size)
    w, h = [round(x * scale) for x in image.size]
    x, y = (s - w) // 2, (s - h) // 2
    a = np.full((s, s, 3), CFG["padding"], np.uint8)
    a[y : y + h, x : x + w] = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    valid = np.zeros((s, s), bool)
    valid[y : y + h, x : x + w] = True
    return a, valid


def variants(a, valid):
    ys, xs = np.where(valid)
    left, top = xs.min(), ys.min()
    width, height = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
    area = height * width
    blank = np.zeros_like(valid)

    def square(frac, dx=0):
        side = round(math.sqrt(area * frac))
        x, y = left + (width - side) // 2 + dx, top + (height - side) // 2
        mask = blank.copy()
        mask[y : y + side, x : x + side] = True
        if mask.sum() != side**2 or (mask & ~valid).any():
            raise ValueError("Object outside valid area")
        return mask

    moving = square(0.10, -56)
    anchor = a.copy()
    anchor[moving] = (235, 38, 45)
    yield "object", 0, anchor, moving, blank
    for condition, levels in CFG["conditions"].items():
        for level in levels:
            b, border = a.copy(), blank.copy()
            if condition == "A":
                mask = square(level)
                b[mask] = (30, 105, 220)
            elif condition == "B":
                target = square(0.10, level - 56)
                b[target] = (235, 38, 45)
                mask = moving | target
            elif condition == "C":
                b[valid] = np.clip(np.rint(a[valid].astype(np.float32) * level), 0, 255)
                mask = valid
            elif condition == "D":
                src = np.maximum(xs - level, left)
                b[ys, xs] = a[ys, src]
                border[ys, xs] = xs < left + level
                mask = valid
            else:
                raise ValueError(condition)
            yield condition, level, b, mask, border
