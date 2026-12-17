import json

from vlm_cache.config import OUT, RUN, STAGE, fingerprint
from vlm_cache.dataset import prepare


def check(stage):
    path = RUN / stage / "passed.json"
    if not path.is_file() or json.loads(path.read_text())["fingerprint"] != fingerprint():
        raise RuntimeError(f"Run {stage} with the current configuration before {STAGE}")


check("e0")
if STAGE == "full":
    check("smoke")
(OUT / "passed.json").unlink(missing_ok=True)
prepare()
