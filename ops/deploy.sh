source "$(dirname "$0")/common.sh"
remote "mkdir -p '$root'"
rsync -az --exclude '__pycache__' --exclude '.pytest_cache' configs src scripts ops tests requirements.txt README.md .gitignore RQ1*.md "$host:$root/"
