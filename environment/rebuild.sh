#!/usr/bin/env bash
# Rebuild only in a new virtualenv. Nothing in this file starts a GPU job.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
py=${PYTHON311:-python3.11}
venv=${TOWEL_VENV:-"$root/.venv"}
rev=0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
test -f "$root/code/scripts/train.py" || { echo 'Missing code/scripts/train.py' >&2; exit 1; }
if [[ -e "$venv" || -L "$venv" ]]; then
    echo "Refusing to modify an existing environment. Try bash environment/check.sh first." >&2
    exit 2
fi
command -v git >/dev/null
command -v tar >/dev/null
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"$py" -c 'import sys, platform; assert sys.version_info[:2]==(3,11) and sys.platform=="linux" and platform.machine()=="x86_64", "Use Linux x86_64 with Python 3.11"'
# mkdir is deliberately exclusive. All patches apply only to this new private environment.
mkdir -- "$venv"
venv=$(cd "$venv" && pwd -P)
if "$py" -c 'import ensurepip' 2>/dev/null; then
    "$py" -m venv "$venv"
else
    echo 'Python 3.11 with the venv/ensurepip modules is required.' >&2
    exit 2
fi
python="$venv/bin/python"
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-"$venv/build-cache"}
export TMPDIR=${TMPDIR:-"$venv/build-tmp"}
mkdir -p -- "$TMPDIR"
# LeRobot is used for imports by the original data_loader. Only the imported training
# dependencies are pinned here. No robot drivers, desktop services or simulation stacks.
if [[ -n "${LEROBOT_GIT_DIR:-}" ]]; then
    source_repo=$LEROBOT_GIT_DIR
else
    source_repo="$venv/lerobot-git"
    git init --quiet "$source_repo"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$source_repo" fetch --depth=1 --no-tags \
        https://github.com/huggingface/lerobot.git "$rev"
fi
[[ $(git -C "$source_repo" rev-parse --verify "$rev^{commit}") == "$rev" ]]
src=lerobot
if ! git -C "$source_repo" cat-file -e "$rev:$src/__init__.py" 2>/dev/null; then
    src=src/lerobot
fi
git -C "$source_repo" cat-file -e "$rev:$src/__init__.py"
mkdir -p -- "$venv/sources/lerobot"
git -C "$source_repo" archive --format=tar "$rev:$src" | tar -xf - -C "$venv/sources/lerobot"
for license in LICENSE LICENSE.txt LICENSE.md; do
    if git -C "$source_repo" cat-file -e "$rev:$license" 2>/dev/null; then
        git -C "$source_repo" archive --format=tar "$rev" -- "$license" | tar -xf - -C "$venv/sources"
        break
    fi
done
"$python" -m pip install --disable-pip-version-check -r "$root/environment/requirements.txt"
"$python" -m pip check
"$python" -B "$root/environment/check_env.py" --prepare "$venv"
TOWEL_VENV="$venv" bash "$root/environment/check.sh"
