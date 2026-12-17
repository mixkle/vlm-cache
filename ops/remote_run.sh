source "$(dirname "$0")/common.sh"
case "${1:-}" in
  verify-temporal|setup|e2|e2-analyze|e3|e4|temporal|e0|e1-smoke|e1-full|report|all|test|gpu|verify) ;;
  *) echo 'Expected verify-temporal, e2, e2-analyze, e3, e4, temporal, setup, test, gpu, e0, e1-smoke, e1-full, report, verify or all' >&2; exit 2 ;;
esac
remote "cd '$root' && VLM_PYTHON='$VLM_PYTHON' RUN_ID='$RUN_ID' bash scripts/stage.sh '$1'"
