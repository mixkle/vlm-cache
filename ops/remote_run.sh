source "$(dirname "$0")/common.sh"
case "${1:-}" in
  setup|e0|e1-smoke|e1-full|report|all|test|gpu|verify) ;;
  *) echo 'Expected setup, test, gpu, e0, e1-smoke, e1-full, report, verify or all' >&2; exit 2 ;;
esac
remote "cd '$root' && VLM_PYTHON='$VLM_PYTHON' RUN_ID='$RUN_ID' bash scripts/stage.sh '$1'"
