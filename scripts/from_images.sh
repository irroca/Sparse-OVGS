#!/usr/bin/env bash
# CUDA_VISIBLE_DEVICES=0 bash scripts/from_images.sh desk /path/to/photos [--offload]
set -eo pipefail
if [[ $# -lt 2 ]]; then
    echo 'Usage: bash scripts/from_images.sh SCENE IMAGE_DIR [--offload] [--max-gpu-gb GiB] [--steps N]' >&2
    exit 2
fi
scene=$1
images=$2
shift 2
[[ "$images" == /* ]] || images="$PWD/$images"
cd "$(dirname "$0")/.."
source scripts/env.sh
exec python src/import_views.py --build --scene "$scene" --images "$images" "$@"
