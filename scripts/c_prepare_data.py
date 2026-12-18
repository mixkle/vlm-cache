from vlm_cache.context_data import MAN, prepare_data

if (MAN / "frozen_manifest.json").exists():
    raise SystemExit("This run is already frozen")
prepare_data()
