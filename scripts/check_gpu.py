import sys

from vlm_cache.gpu import launch

args = sys.argv[1:]
wait = args[:1] == ["--wait"]
sys.exit(launch(args[1:] if wait else args, wait_seconds=5 if wait else None))
