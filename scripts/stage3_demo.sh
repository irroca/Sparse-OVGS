#!/usr/bin/env bash
# From an independent photo directory to a local editor.
set -eo pipefail
if [[ $# -lt 3 ]]; then
    echo 'Usage: bash scripts/stage3_demo.sh SCENE IMAGE_DIR "red toy chair" "green apple" ...' >&2
    exit 2
fi
scene=$1
images=$2
shift 2
[[ "$images" == /* ]] || images="$PWD/$images"
cd "$(dirname "$0")/.."
source scripts/env.sh
bash scripts/from_images.sh "$scene" "$images" --offload --max-gpu-gb 5
if [[ ! -f outputs/stage3/photos/$scene/s0/dual.pt ]]; then
    python src/instance.py "$scene" photos --modes dual
fi
opts=(--first "${FIRST:-0}")
if [[ "${ONLINE:-0}" == 1 ]]; then opts+=(--serve --port "${PORT:-8765}"); fi
if [[ "${BENCHMARK:-0}" == 1 ]]; then opts+=(--benchmark); fi
python src/editor.py "$scene" photos --queries "$@" "${opts[@]}"
echo "Open results/stage3/editor/$scene/index.html"
