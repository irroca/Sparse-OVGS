#!/usr/bin/env bash
set -eo pipefail
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=${1:-0}
shift || true
scenes=("$@")
if [[ ${#scenes[@]} -eq 0 ]];then scenes=(teatime ramen figurines waldo_kitchen);fi
for s in "${scenes[@]}"; do
  out=outputs/stage2/new12/$s
  target=results/stage2/transfer/new12/$s
  data=data/stage2/$s
  mkdir -p "$out" "$target"
  if [[ ! -s $data/cameras.npz ]]; then python src/resplit.py "$s"; fi
  if [[ ! -s $out/vggt12.npz ]]; then
    free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
    args=(--max-gpu-gb 10)
    if (( free < 11500 ));then args=(--offload --max-gpu-gb 4);fi
    if (( free < 6000 ));then echo "Only $free MiB free on device $CUDA_VISIBLE_DEVICES"; exit 2;fi
    python src/vggt_geometry.py --scene "$data" --views 12 --max-points 60000 --out "$out/vggt12.npz" "${args[@]}" | tee "$target/geometry.log"
  fi
  if [[ ! -s $out/fit.json ]];then
    python src/fit.py --scene "$data" --geometry "$out/vggt12.npz" --steps 1200 --seed 0 --out "$out"
  fi
  cp "$out/fit.json" "$target/"
  if [[ ! -f $out/regions.done ]];then
    python src/regions.py --scene "$data" --views 12 --out "$out/regions"
    touch "$out/regions.done"
  fi
  echo "ready $s"
done
