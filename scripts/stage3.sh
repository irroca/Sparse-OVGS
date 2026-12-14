#!/usr/bin/env bash
# Fixed-budget reproduction after stages one and two. One GPU suffices.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=${1:-0}
mkdir -p logs/stage3
python -m unittest discover -s tests -v
if [[ ! -f data/stage3/ycbv_48/split.json || ! -f data/stage3/ycbv_49/split.json ]]; then
    python src/prepare_external.py --download
fi
for scene in ycbv_48 ycbv_49; do
    bash scripts/stage3_external.sh "$scene"
done
for scene in figurines ramen teatime waldo_kitchen ycbv_48 ycbv_49; do
    settings=(old6 old12 new12)
    if [[ $scene == ycbv_* ]]; then settings=(ycb6); fi
    python src/instance.py "$scene" "${settings[@]}" --modes pull contrast dual_pull dual
    python src/stage3.py "$scene" "${settings[@]}"
    python src/refine.py "$scene" "${settings[@]}"
    if [[ $scene == ycbv_* ]]; then python src/refine.py "$scene" ycb6 --replay; fi
    if [[ $scene == figurines || $scene == ycbv_* ]]; then
        if [[ $scene == figurines ]]; then settings=(old6 old12); fi
        bash scripts/stage3_repeat.sh "$scene" "${settings[@]}"
        python src/edit_budget.py "$scene" "${settings[@]}"
    fi
done
python src/stage3_report.py
python src/stage3_cases.py
