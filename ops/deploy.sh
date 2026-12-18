source "$(dirname "$0")/common.sh"
extra=()
if [[ -f Context_Induced_Visual_KV_Offset_Preliminary_Plan.md ]]; then extra+=(Context_Induced_Visual_KV_Offset_Preliminary_Plan.md); fi
remote "mkdir -p '$root'"
rsync -az --exclude '__pycache__' --exclude '.pytest_cache' configs src scripts ops tests requirements.txt README.md .gitignore RQ1*.md "${extra[@]}" "$host:$root/"
