set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .env.local ]]; then source .env.local; fi
host=${VLM_HOST:?Set VLM_HOST in .env.local or the environment}
root=${VLM_ROOT:?Set VLM_ROOT in .env.local or the environment}
VLM_PYTHON=${VLM_PYTHON:-3.11.16}
[[ "$VLM_PYTHON" =~ ^[a-zA-Z0-9._/-]+$ ]]
[[ "$root" =~ ^/[a-zA-Z0-9._/-]+$ ]]
export RSYNC_RSH="ssh -o StrictHostKeyChecking=yes -o ControlMaster=auto -o ControlPersist=10m -o ControlPath=$PWD/.ssh-control"
remote() { $RSYNC_RSH "$host" "$@"; }
export RUN_ID=${RUN_ID:-rq1_v1}
[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
