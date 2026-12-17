import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from vlm_cache.config import CFG, sha, write_json

root = Path("data/raw")
root.mkdir(parents=True, exist_ok=True)


def get(record):
    path = root / record["file_name"]
    url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{path.name}"
    if not path.is_file():
        temp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", "--max-time", "90", "-o", temp, url], check=True
        )
        temp.replace(path)
    with Image.open(path) as im:
        if im.size != (record["width"], record["height"]):
            raise ValueError(path)
        im.load()
    checksum = sha(path)
    if record.get("sha256", checksum) != checksum:
        raise ValueError(f"Hash mismatch {path}")
    return dict(record, source=url, sha256=checksum)


records = json.loads(Path("configs/coco.json").read_text())
assert [r["id"] for r in records] == CFG["backgrounds"]
with ThreadPoolExecutor(4) as pool:
    write_json(root / "sources.json", list(pool.map(get, records)))
print("COCO sources verified:", len(records))
