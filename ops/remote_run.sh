source "$(dirname "$0")/common.sh"
if [[ ${1:-} == ctx-* ]]; then export RUN_ID=ctx_offset_v1; fi
case "${1:-}" in
  ctx-prepare|ctx-freeze|ctx-c0|ctx-smoke|ctx-full|ctx-c1|ctx-c2|ctx-report|ctx-verify|ctx-all) ;;
  verify-temporal|setup|e2|e2-analyze|e3|e4|temporal|e0|e1-smoke|e1-full|report|all|test|gpu|verify) ;;
  *) echo 'Expected verify-temporal, e2, e2-analyze, e3, e4, temporal, setup, test, gpu, e0, e1-smoke, e1-full, report, verify or all' >&2; exit 2 ;;
esac
if [[ $1 == ctx-freeze ]]; then
    review="results/$RUN_ID/review/approved.json"
    test -s "$review" || { echo "Missing human review: $review" >&2; exit 2; }
    rsync -az "$review" "$host:$root/runs/$RUN_ID/review/"
fi
remote "cd '$root' && VLM_PYTHON='$VLM_PYTHON' RUN_ID='$RUN_ID' bash scripts/stage.sh '$1'"
