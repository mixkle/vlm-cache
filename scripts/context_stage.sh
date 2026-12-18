set -euo pipefail
[[ $RUN_ID == ctx_offset_v1 ]] || exit 2
gpu_options=()
if [[ $1 == ctx-watch ]]; then
    gpu_options+=(--wait)
    trap 'rc=$?; echo "$(date -Iseconds) ctx-watch finished rc=$rc"' EXIT
fi

ctx_run() {
    echo "$(date -Iseconds) $*"
    "$@"
}
ctx_collect() {
    STAGE="$1" ctx_run python scripts/check_gpu.py "${gpu_options[@]}" scripts/c_collect_caches.py "$1"
}
ctx_sanity() {
    STAGE=c0 ctx_run python scripts/check_gpu.py "${gpu_options[@]}" scripts/c0_context_sanity.py
}
ctx_analysis() {
    ctx_run python scripts/c_analyze.py "$1" c1
    ctx_run python scripts/c_analyze.py "$1" c2
    ctx_run python scripts/c_report.py "$1"
    ctx_run python scripts/c_verify.py "$1"
}
ctx_smoke() {
    ctx_collect smoke
    ctx_analysis smoke
}
case "$1" in
  ctx-prepare)
    python scripts/c_prepare_data.py
    python scripts/c_prepare_contexts.py ;;
  ctx-freeze) python scripts/c_freeze_manifests.py ;;
  ctx-*)
    python -c 'from vlm_cache.context_review import frozen; frozen()'
    case "$1" in
      ctx-c0) ctx_sanity ;;
      ctx-smoke) ctx_smoke ;;
      ctx-full) ctx_collect full ;;
      ctx-c1|ctx-c2) python scripts/c_analyze.py full "${1#ctx-}" ;;
      ctx-report) python scripts/c_report.py full ;;
      ctx-verify) python scripts/c_verify.py full ;;
      ctx-all|ctx-watch)
        ctx_sanity
        ctx_smoke
        ctx_collect full
        ctx_analysis full ;;
      *) exit 2 ;;
    esac ;;
  *) exit 2 ;;
esac
