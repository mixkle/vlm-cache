import sys
from vlm_cache.gpu import launch

sys.exit(launch(sys.argv[1:]))
