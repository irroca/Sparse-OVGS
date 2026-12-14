#!/usr/bin/env bash
# Re-evaluate after the first three stages and four new scene fits are available.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=${1:-0}
mkdir -p logs/stage4 results/stage4 outputs/stage4
python -m unittest discover -s tests -v 2>&1 | tee logs/stage4/tests.log
python src/stage4_diagnose.py | tee logs/stage4/diagnose.log
for split in dev valid test lerf; do
    case "$split" in
        dev) sets=(ycbv_48 ycbv_49) ;;
        valid) sets=(ycbv_50 ycbv_51) ;;
        test) sets=(ycbv_52 ycbv_53) ;;
        lerf) sets=(old6 old12) ;;
    esac
    python src/stage4_predict.py "${sets[@]}" | tee "logs/stage4/${split}_predict.log"
    python src/stage4_eval.py "${sets[@]}" | tee "logs/stage4/${split}_eval.log"
done
python src/stage4_report.py | tee logs/stage4/report.log
python src/stage4_cases.py | tee logs/stage4/cases.log
python src/stage4_bench.py | tee logs/stage4/timing.log
python src/stage4_demo.py | tee logs/stage4/demo_export.log
