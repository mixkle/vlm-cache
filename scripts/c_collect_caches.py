import sys
import traceback

from vlm_cache.config import write_json
from vlm_cache.context_cache import collect
from vlm_cache.context_data import ROOT

stage = sys.argv[1]
failure = ROOT / stage / "failure.json"
try:
    collect(stage)
except Exception as exc:
    error = traceback.TracebackException.from_exception(exc)
    tb = exc.__traceback__
    while tb and tb.tb_frame.f_code.co_name != "collect":
        tb = tb.tb_next
    loc = tb.tb_frame.f_locals if tb else {}
    write_json(
        failure,
        dict(
            image_id=loc.get("i"),
            context_id=loc.get("c"),
            completed=len(loc.get("rows", [])),
            reason="".join(error.format_exception_only()),
        ),
    )
    raise
else:
    failure.unlink(missing_ok=True)
