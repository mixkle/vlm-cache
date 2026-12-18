source "$(dirname "$0")/common.sh"
if [[ ${1:-} == ctx-* ]]; then export RUN_ID=ctx_offset_v1; fi
bash ops/deploy.sh
status=0
bash ops/remote_run.sh "${1:-all}" || status=$?
if ! bash ops/pull_results.sh; then
    echo "Result transfer failed. Retry with bash ops/pull_results.sh" >&2
    if [[ $status == 0 ]]; then exit 1; fi
fi
exit "$status"
