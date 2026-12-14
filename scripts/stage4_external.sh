#!/usr/bin/env bash
# Frozen inputs for the next two scenes. Uses exactly the stage-three recipe.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
scene=${1:?expected ycbv_50 or ycbv_51}
[[ "$scene" == ycbv_50 || "$scene" == ycbv_51 ]] || exit 2
data="data/stage4/$scene"
out="outputs/stage4/$scene"
mkdir -p "$out"
python src/vggt_geometry.py --scene "$data" --views 6 --max-points 60000 --offload --max-gpu-gb 5 --out "$out/vggt6.npz"
python src/fit.py --scene "$data" --geometry "$out/vggt6.npz" --out "$out/fit" --steps 1200
python src/regions.py --scene "$data" --views 6 --out "$out/regions"
python src/train_stage4.py "$scene"
cp "$out/fit/fit.json" "results/stage4/ycb6/$scene/fit.json"
