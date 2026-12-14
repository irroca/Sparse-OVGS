#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
s=${1:?ycbv_48 or ycbv_49}
[[ "$s" == ycbv_48 || "$s" == ycbv_49 ]] || exit 2
p="data/stage3/$s"
o="outputs/stage3/$s"
mkdir -p "$o"
python src/vggt_geometry.py --scene "$p" --views 6 --max-points 60000 --offload --max-gpu-gb 5 --out "$o/vggt6.npz"
python src/fit.py --scene "$p" --geometry "$o/vggt6.npz" --out "$o/fit" --steps 1200
python src/regions.py --scene "$p" --views 6 --out "$o/regions"
