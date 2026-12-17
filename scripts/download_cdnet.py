"""CDnet 2014 official archives. Extract only the selected input JPEGs during preparation."""
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from vlm_cache.config import sha, write_json


def fetch(item):
    name, (group, _) = item
    target = Path("data/cdnet") / (name + ".zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://changedetection.net/static/dataset/{group}/{name}.zip"
    if not target.is_file():
        tmp = target.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "1024",
                "--speed-time",
                "60",
                "-C",
                "-",
                "-o",
                tmp,
                url,
            ],
            check=True,
        )
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError(f"Invalid ZIP {name}")
        tmp.replace(target)
    with zipfile.ZipFile(target) as z:
        roi = next(
            x for x in z.namelist() if x.lower().endswith("temporalroi.txt") and "__MACOSX" not in x
        )
        start, end = map(int, z.read(roi).split())
        print(name, start, end, z.namelist()[:3], flush=True)
    return dict(name=name, source=url, sha256=sha(target), start=start, end=end)


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        rows = list(
            pool.map(
                fetch,
                yaml.safe_load(Path("configs/temporal.yaml").read_text())["sequences"].items(),
            )
        )
    write_json(Path("data/cdnet/sources.json"), rows)
