#!/usr/bin/env bash
# Serial jobs on one physical GPU. Supply a GPU index as the first argument.
set -eo pipefail
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=${1:-0}
for n in 6 12;do
    for scene in waldo_kitchen teatime ramen figurines; do
        init=outputs/$scene/vggt$n.npz
        log="logs/vggt${n}_$scene.log"
        run="outputs/$scene/vggt${n}_s0_d0"
        if [[ -s "$run/summary.json" ]];then continue;fi
        free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
        options=(--max-gpu-gb 11)
        if (( free < 14000 ));then options=(--max-gpu-gb 4 --offload);fi
        if (( free < 6000 ));then echo "GPU has only $free MiB free, stopping before $scene $n"; exit 2;fi
        if [[ ! -s "$init" ]];then
            python src/vggt_geometry.py --scene data/prepared/$scene --views "$n" --out "$init" \
                "${options[@]}" --max-points 60000 >"$log" 2>&1
        fi
        bash scripts/run.sh "$scene" vggt "$n" >"logs/${scene}_vggt$n.log" 2>&1
        echo "finished $scene $n"
    done
done
