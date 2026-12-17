"""Download the pinned model into a staging file per artifact, verify before publishing."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "1b5a7674d40a0ac9acef541a46fed12d710bd36b"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEST = Path("models") / MODEL.split("/")[-1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(item):
    name, sha = item
    target = DEST / name
    if not target.exists() or digest(target) != sha:
        tmp = target.with_suffix(target.suffix + ".part")
        url = f"https://www.modelscope.cn/models/{MODEL}/resolve/{REV}/{name}"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--connect-timeout",
                "30",
                "--speed-time",
                "90",
                "--speed-limit",
                "1024",
                "-C",
                "-",
                "-o",
                tmp,
                url,
            ],
            check=True,
        )
        if digest(tmp) != sha:
            tmp.unlink()
            raise ValueError(f"SHA256 mismatch: {name}")
        tmp.replace(target)
    print("verified", name, flush=True)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    checksums = json.loads(Path("configs/model_sha256.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, checksums.items()))
    (DEST / "revision").write_text(REV)
