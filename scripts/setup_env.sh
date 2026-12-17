set -euo pipefail
export UV_CACHE_DIR=$PWD/.cache/uv TMPDIR=$PWD/.cache/tmp UV_HTTP_TIMEOUT=300
mkdir -p "$TMPDIR" .cache/uv
py=${VLM_PYTHON:-3.11.16}
[[ -x .venv/bin/python ]] || uv venv -p "$py" .venv
if ! .venv/bin/python - <<'PY'
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
try:
    required = [line.split("==") for line in Path("requirements.txt").read_text().splitlines()]
    raise SystemExit(int(not all(version(name) == v for name, v in required)))
except PackageNotFoundError:
    raise SystemExit(1)
PY
then
    uv pip install 'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121' --index-url https://download.pytorch.org/whl/cu121
    uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple
fi
uv pip check
uv pip freeze > .cache/environment.txt
