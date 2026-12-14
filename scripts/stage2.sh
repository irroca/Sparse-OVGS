#!/usr/bin/env bash
# Sequential reproduction from stage 1 caches on one GPU.
set -eo pipefail
source scripts/env.sh
gpu=${1:-0}
export CUDA_VISIBLE_DEVICES="$gpu"
mkdir -p logs/stage2
python src/candidate_diagnostic.py --populate >logs/stage2/candidates.log 2>&1
for s in teatime ramen figurines waldo_kitchen; do
    bash scripts/stage2_fit.sh "$s" "$gpu" >logs/stage2/fit_"$s".log 2>&1
    python src/stage2.py "$s" >logs/stage2/eval_"$s".log 2>&1
    bash scripts/stage2_resplit.sh "$gpu" "$s" >logs/stage2/resplit_"$s".log 2>&1
    python src/transfer.py "$s" >logs/stage2/transfer_"$s".log 2>&1
    python src/anchor.py "$s" >logs/stage2/anchor_"$s".log 2>&1
    python src/area_check.py "$s" >logs/stage2/area_"$s".log 2>&1
done
python src/subset_report.py
python src/stage2_report.py
for m in joint confidence; do
    python src/edit.py --scene data/prepared/ramen --run outputs/ramen/vggt12_s0_d0 \
        --regions outputs/ramen/regions --query spoon --method "$m" --out results/stage2/edits/"$m"
done
python src/stage2_gallery.py
