source "$(dirname "$0")/common.sh"
mkdir -p "results/$RUN_ID"
filters=()
if [[ $RUN_ID == ctx_offset_v1 ]]; then
    filters+=(--exclude='*.npy' --exclude='*.npz' --exclude='approved.json' --exclude='detail/'
        --exclude='offset_norms.csv' --exclude='c1_token_summary.csv' --exclude='c?_prediction.csv')
fi
rsync -az "${filters[@]}" --exclude='.lock' --exclude='cache/' --exclude='*.parquet' --exclude='*.part' --exclude='*.safetensors' \
    "$host:$root/runs/$RUN_ID/" "results/$RUN_ID/"
