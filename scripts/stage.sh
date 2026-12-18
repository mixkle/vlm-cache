set -euo pipefail
export LC_ALL=C.UTF-8 PYTHONUTF8=1
export PYTHONPATH=$PWD/src MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HOME=$PWD/.cache/huggingface MPLCONFIGDIR=$PWD/.cache/mpl TMPDIR=$PWD/.cache/tmp
export RUN_ID=${RUN_ID:-rq1_v1}
run=runs/$RUN_ID
mkdir -p "$run/logs" "$TMPDIR"
exec 9>"$run/.lock"
flock -n 9 || { echo "Run already active"; exit 1; }
exec > >(tee -a "$run/logs/$1.log") 2>&1
echo "$(date -Iseconds) $RUN_ID $1"
export PATH="$PWD/.venv/bin:$PATH"
setup() {
    bash scripts/setup_env.sh
    python scripts/download_model.py
    python scripts/download_images.py
    python -m pytest -q
}
e0() {
    export STAGE=e0
    mkdir -p "$run/e0"
    python scripts/check_gpu.py scripts/e0_smoke.py 2>&1 | tee "$run/e0/e0_smoke.log"
}
e1() {
    export STAGE="$1"
    test -s "$run/e0/passed.json" || { echo "E0 required"; return 1; }
    if [[ $1 == full ]]; then
        test -s "$run/smoke/passed.json" || { echo "E1 smoke required"; return 1; }
    fi
    python scripts/prepare_e1.py
    python scripts/check_gpu.py scripts/extract_cache.py
    python scripts/e1_controlled.py
    python scripts/generate_report.py
}
e2() {
    export STAGE=e2
    python scripts/download_cdnet.py
    python scripts/prepare_e2.py
    python scripts/check_gpu.py scripts/extract_cache.py
    python scripts/e2_temporal.py
}
e3() {
    export STAGE=e3
    python scripts/e3_token_layer.py
    python scripts/temporal_diagnostics.py
}
e4() {
    export STAGE=e4
    python scripts/prepare_e4.py
    python scripts/check_gpu.py scripts/e4_reuse.py
    python scripts/e4_report.py
}
case "$1" in
  ctx-*) bash scripts/context_stage.sh "$1" ;;
  verify-temporal) python scripts/verify_temporal.py; python scripts/temporal_summary.py ;;
  e2) e2 ;;
  e2-analyze) STAGE=e2 python scripts/e2_temporal.py ;;
  e3) e3 ;;
  e4) e4 ;;
  temporal) e2; e3; e4; python scripts/verify_temporal.py; python scripts/temporal_summary.py ;;
  setup) setup ;;
  test) python -m pytest -q ;;
  verify) python scripts/verify_results.py ;;
  gpu) python scripts/check_gpu.py ;;
  e0) e0 ;;
  e1-smoke) e1 smoke ;;
  e1-full) e1 full ;;
  report)
    export STAGE=full
    if [[ ! -e "$run/full/metrics/kv_pair_metrics.csv" ]]; then export STAGE=smoke; fi
    python scripts/generate_report.py ;;
  all) setup; e0; e1 smoke; e1 full ;;
  *) exit 2 ;;
esac
echo "Completed $(date -Iseconds)"
