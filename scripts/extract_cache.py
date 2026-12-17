import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from PIL import Image

from vlm_cache.cache import load_visual_cache, save_visual_cache, validate_pair_alignment
from vlm_cache.config import OUT, RUN, fingerprint, sha
from vlm_cache.modeling import extract_visual_kv, load_model, prepare_inputs


def main():
    ok = json.loads((RUN / "e0/passed.json").read_text())
    if ok["fingerprint"] != fingerprint():
        raise RuntimeError("Re-run E0 after code or configuration changes")
    ref = json.loads((RUN / "e0/e0_cache_metadata.json").read_text())["A1"]
    manifest = OUT / "manifests/frames.csv"
    df = pd.read_csv(manifest)
    model = None
    for i, row in enumerate(df.itertuples()):
        if sha(Path(row.path)) != row.sha256:
            raise ValueError(f"Changed frame {row.path}")
        path = RUN / "cache" / f"{row.frame_id}.safetensors"
        expected = dict(**ok, frame_id=row.frame_id, image_sha256=row.sha256)
        try:
            c, meta = load_visual_cache(path, expected)
            validate_pair_alignment(ref, meta)
            status = "resumed"
        except (OSError, ValueError, KeyError):
            if model is None:
                model, processor = load_model()
            inputs = prepare_inputs(Image.open(row.path), processor)
            c, meta = extract_visual_kv(model, inputs)
            validate_pair_alignment(ref, meta)
            meta.update(expected)
            start = perf_counter()
            save_visual_cache(c, meta, path)
            status = (
                f"prefill={meta['prefill_ms']:.2f} ms save={1000*(perf_counter()-start):.2f} ms"
            )
        print(f"{i+1}/{len(df)} {row.frame_id} {status}")
        df.loc[i, "n_img_tokens"] = len(meta["visual_idx"])
        df.loc[i, "image_grid_thw"] = json.dumps(meta["image_grid_thw"])
    df.to_csv(manifest, index=False)


if __name__ == "__main__":
    main()
