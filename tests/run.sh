#!/bin/zsh
# Runs rigel's checks. Usage: tests/run.sh [pytest arguments]
# uv makes the Python environment the first time; nothing else is written.
# Checks that need the GPU wait until it and 3 GB of memory are free, and no two of them run at the same time (see
# tests/conftest.py). A check that fails can keep its model in memory; all together never take more than 8 GB.
# --confcutdir=. keeps pytest out of the folders above rigel. Without it, it looks into everything in your home folder.
cd ${0:A:h:h}
export RIGEL_MOST_GB=${RIGEL_MOST_GB:-8} PYTHONDONTWRITEBYTECODE=1
exec uv run --group test python -m pytest -q -p no:cacheprovider --rootdir=. --confcutdir=. -c /dev/null ${@:-tests}
