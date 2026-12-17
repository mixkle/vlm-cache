source "$(dirname "$0")/common.sh"
mkdir -p "results/$RUN_ID"
rsync -az --exclude='.lock' --exclude='cache/' --exclude='*.parquet' --exclude='*.part' --exclude='*.safetensors' \
    "$host:$root/runs/$RUN_ID/" "results/$RUN_ID/"
