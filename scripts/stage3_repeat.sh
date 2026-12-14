#!/usr/bin/env bash
# Additional instance seeds, with the very same frozen geometry.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
scene=${1:?scene}; shift
for seed in 1 2; do
    python src/instance.py "$scene" "$@" --seed "$seed" --modes pull contrast dual_pull dual
    python src/refine.py "$scene" "$@" --seed "$seed"
    if [[ "$scene" == ycbv_* ]]; then
        python src/refine.py "$scene" ycb6 --seed "$seed" --replay
    fi
done
