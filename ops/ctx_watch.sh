#!/usr/bin/env bash
# Standalone server job plus an optional local result collector.
source "$(dirname "$0")/common.sh"
export RUN_ID=ctx_offset_v1
name=vlm-ctx-offset-v1
run="$root/runs/$RUN_ID"
case "${1:-status}" in
  start)
    remote "cd '$root' && test -s '$run/manifests/frozen_manifest.json' &&
        tmux new-session -d -s '$name' -c '$root' 'exec env RUN_ID=$RUN_ID bash scripts/stage.sh ctx-watch'"
    echo "Remote tmux session started: $name"
    bash ops/ctx_watch.sh follow ;;
  status)
    remote "cd '$run' && { tmux has-session -t '=$name' 2>/dev/null && echo ACTIVE || echo INACTIVE;
        test ! -f watch_gpu.json || cat watch_gpu.json; echo; tail -n 12 logs/ctx-watch.log; }" ;;
  follow)
    mkdir -p "results/$RUN_ID/logs"
    if ! tmux has-session -t "=$name-pull" 2>/dev/null; then
        tmux new-session -d -s "$name-pull" -c "$PWD" \
            'exec bash ops/ctx_watch.sh collect >> .cache/ctx-watch-pull.log 2>&1'
    fi
    echo "Local result collector: $name-pull" ;;
  collect)
    export RSYNC_RSH="$RSYNC_RSH -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3"
    echo "$(date -Iseconds) Waiting for remote session"
    until remote "while tmux has-session -t '=$name' 2>/dev/null; do sleep 10; done"; do
        sleep 60
    done
    # Reuse the existing SSH connection. Never request a password in a detached job.
    export SSH_ASKPASS_REQUIRE=never
    for attempt in 1 2 3; do
        if bash ops/pull_results.sh </dev/null; then
            echo "$(date -Iseconds) Results synchronized"
            exit 0
        fi
        sleep 30
    done
    exit 1 ;;
  *) echo 'Usage: bash ops/ctx_watch.sh start|status|follow' >&2; exit 2 ;;
esac
