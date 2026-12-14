#!/usr/bin/env bash
# Run inside the isolated project root, after the first stage.
set -eo pipefail
source scripts/env.sh
scene=${1:?scene}
export CUDA_VISIBLE_DEVICES=${2:-0}
test -s outputs/"$scene"/vggt12_s0_d0/gaussians.pt
for seed in 1 2; do
    out=outputs/stage2/"$scene"/s"$seed"
    if [[ ! -s "$out/fit.json" || ! -s "$out/gaussians.pt" ]]; then
        mkdir -p "$out"
        python src/fit.py --scene data/prepared/"$scene" --geometry outputs/"$scene"/vggt12.npz \
          --seed "$seed" --steps 1200 --out "$out" | tee "$out/fit.log"
    fi
    mkdir -p results/stage2/"$scene"/s"$seed"
    cp "$out"/fit.json results/stage2/"$scene"/s"$seed"/
done
echo "finished fits $scene"
