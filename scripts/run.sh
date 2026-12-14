#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh teatime stereo 6 [seed] [depth weight]
set -eo pipefail
source scripts/env.sh
scene=${1:?scene}; method=${2:?stereo or vggt}; views=${3:?6 or 12 views}
seed=${4:-0}; depth=${5:-0}
base=outputs/$scene
path=data/prepared/$scene
id="${method}${views}_s${seed}_d${depth}"
run="$base/$id"
mkdir -p "$run"
case "$method" in
    stereo) script=stereo ;;
    vggt) script=vggt_geometry ;;
    *) echo 'Choose stereo or vggt' >&2; exit 2 ;;
esac
case "$views" in
    6) support="3 6" ;;
    12) support="3 6 12" ;;
    *) echo 'Choose 6 or 12 views' >&2; exit 2 ;;
esac
if [[ ! -f "$base/$method$views.npz" ]]; then
    python "src/$script.py" --scene "$path" --views "$views" --max-points 60000 \
        --out "$base/$method$views.npz" | tee "$run/geometry.log"
fi
python src/fit.py --scene "$path" --geometry "$base/$method$views.npz" --out "$run" \
    --steps 1200 --seed "$seed" --depth "$depth" | tee "$run/fit.log"
python src/evaluate.py --scene "$path" --regions "$base/regions" --run "$run" \
    --support $support --save-maps | tee "$run/eval.log"
