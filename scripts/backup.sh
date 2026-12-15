#!/usr/bin/env bash
# Snapshot the whole repository (including tracked model weights) to a file
# outside the workspace, so a workspace reset cannot lose committed work.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-/home/paul/backups/n-bot.bundle}
git -C "$repo" bundle create "$dest" --all
echo "wrote $dest"
