import itertools
import platform
import json
import shutil
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from vlm_cache.cache import save_visual_cache, validate_pair_alignment
from vlm_cache.config import CFG, CONFIG, MODEL, RUN, OUT, write_json
from vlm_cache.kv_metrics import compare, summary
from vlm_cache.modeling import extract_visual_kv, load_model, prepare_inputs
from vlm_cache.transforms import letterbox


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "passed.json").unlink(missing_ok=True)
    shutil.copy(CONFIG, RUN / "config.yaml")
    shutil.copy(".cache/environment.txt", RUN / "pip_freeze.txt")
    model, proc = load_model()
    write_json(
        RUN / "environment.json",
        dict(
            python=platform.python_version(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=json.loads((OUT / "gpu.json").read_text()),
            model=CFG["model"],
            revision=CFG["revision"],
            dtype=str(model.dtype),
            attention=model.config._attn_implementation,
            processor=json.loads(proc.image_processor.to_json_string()),
        ),
    )
    images = []
    for label, i in zip(["A", "B"], CFG["backgrounds"]):
        a, _ = letterbox(Image.open(f"data/raw/{i:012d}.jpg"))
        im = Image.fromarray(a)
        im.save(OUT / f"{label}.png")
        images.append(prepare_inputs(im, proc))
    for _ in range(2):
        extract_visual_kv(model, images[0])
    cache, meta, times = {}, {}, []
    for name in ("A1", "A2", "A3", "A4", "A5", "B"):
        c, m = extract_visual_kv(model, images[int(name == "B")])
        tick = perf_counter()
        save_visual_cache(c, m, OUT / "cache" / f"{name}.safetensors")
        times.append(
            dict(
                frame=name,
                save_ms=1000 * (perf_counter() - tick),
                **{k: m[k] for k in ("prefill_ms", "transfer_ms", "peak_mib")},
            )
        )
        if name not in ("A4", "A5"):
            cache[name], meta[name] = c, m
        print(name, times[-1])
    perf = pd.DataFrame(times[:5])
    write_json(
        OUT / "e0_performance.json",
        dict(
            records=times,
            mean=perf.mean(numeric_only=True).to_dict(),
            peak_mib=float(perf.peak_mib.max()),
        ),
    )
    write_json(OUT / "e0_cache_metadata.json", meta)
    rows, layers = [], []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for a, b in [*itertools.combinations(["A1", "A2", "A3"], 2), ("A1", "B")]:
        validate_pair_alignment(meta[a], meta[b])
        for ax, kind in zip(axes, ["K", "V"]):
            m = compare(cache[a][kind], cache[b][kind])
            ident = dict(pair=f"{a}/{b}", kv_type=kind, same=b != "B")
            rows.append({**ident, **summary(m)})
            layers.append(
                pd.DataFrame(dict(**ident, layer=np.arange(36), **summary(m, per_layer=True)))
            )
            ax.hist(m["relative_l2"].flatten(), bins=60, histtype="step", label=ident["pair"])
            ax.set(title=kind, xlabel="Relative L2", ylabel="Head vectors")
            ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"e0_similarity_distribution.{ext}")
    plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e0_pair_metrics.csv", index=False)
    pd.concat(layers).to_csv(OUT / "e0_layer_metrics.csv", index=False)
    lines = [
        "# E0 缓存一致性检查",
        "",
        f"视觉缓存形状为 `{meta['A1']['shape']}`，精度为 {meta['A1']['dtype']}。",
        f"预热两次后，五次测量的平均 Prefill 耗时为 {perf.prefill_ms.mean():.2f} ms，峰值显存为 {perf.peak_mib.max():.1f} MiB。",
        f"平均 GPU 到 CPU 转移耗时为 {perf.transfer_ms.mean():.2f} ms，平均保存耗时为 {perf.save_ms.mean():.2f} ms。",
        "",
    ]
    passed = True
    for kind, group in df.groupby("kv_type"):
        noise = group[group.same].relative_l2_p95.max()
        signal = group[~group.same].relative_l2_median.iloc[0]
        passed &= bool(
            noise <= CFG["e0_tolerance"] and signal > max(10 * noise, CFG["e0_tolerance"])
        )
        lines.append(f"- {kind} 同图误差 P95 最大值为 {noise:.6g}，跨图误差中位数为 {signal:.6g}。")
    lines.extend(
        ["", "检查通过。" if passed else "检查失败，暂停 E1。", "", "![误差分布](e0_similarity_distribution.png)"]
    )
    (OUT / "e0_report.md").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")
    if not passed:
        raise RuntimeError("E0 numerical validation failed")
    write_json(
        OUT / "passed.json", dict(fingerprint=model.study_fingerprint, dtype=meta["A1"]["dtype"])
    )


if __name__ == "__main__":
    main()
