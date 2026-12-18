import sys

from vlm_cache.context_cache import mark
from vlm_cache.context_data import ROOT
from vlm_cache.context_offsets import Study, analyze
from vlm_cache.offset_prediction import predict

stage, which = sys.argv[1:]
(ROOT / stage / (which + ".json")).unlink(missing_ok=True)
study = Study(stage)
analyze(study, which)
predict(study, which).to_csv(study.folder / (which + "_prediction.csv"), index=False)
mark(stage, which)
