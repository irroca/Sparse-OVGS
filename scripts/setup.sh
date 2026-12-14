#!/usr/bin/env bash
# Linux x86_64, Python 3.12, CUDA 13.0 compiler, L40. Run from the project root.
set -eo pipefail
mkdir -p cache/tmp weights/clip data external logs
export TMPDIR="$PWD/cache/tmp" PIP_CACHE_DIR="$PWD/cache/pip" XDG_CACHE_HOME="$PWD/cache"
if [[ ! -f .venv/bin/python ]];then python3.12 -m venv .venv;fi
source .venv/bin/activate
python -m pip install uv==0.13.15
UV_HTTP_TIMEOUT=200 uv pip install --index-url https://pypi.org/simple -r requirements.lock
checkout() {
    local name=$1 revision=$2
    if [[ ! -d external/$name ]];then
        git clone --no-checkout "https://github.com/facebookresearch/$name.git" "external/$name"
        git -C "external/$name" checkout --detach "$revision"
    fi
    [[ $(git -C "external/$name" rev-parse HEAD) == "$revision" ]] || { echo "Unexpected $name revision";exit 1; }
}
checkout vggt a288dd0f14786c93483e45524328726ab7b1b4ce
checkout sam2 2b90b9f5ceec907a1c18123530e92e794ad901a4
hf=${HF_ENDPOINT:-https://huggingface.co}
fetch() {
    local url=$1 dest=$2
    if [[ ! -s "$dest" ]];then
        curl --fail --retry 4 -LSs -C - -o "$dest.part" "$url"
        mv "$dest.part" "$dest"
    fi
}
fetch "$hf/datasets/MinghanQin/lerf_ovs/resolve/dd6993bbbbc75140ca4ff7751466f132b1fb916b/lerf_ovs.zip" data/lerf_ovs.zip
fetch 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt' weights/sam2.1_hiera_tiny.pt
for f in config.json tokenizer_config.json tokenizer.json merges.txt vocab.json preprocessor_config.json special_tokens_map.json pytorch_model.bin;do
    fetch "$hf/openai/clip-vit-base-patch16/resolve/main/$f" "weights/clip/$f"
done
sha256sum -c checksums.sha256
source scripts/env.sh
python src/prepare.py | tee logs/prepare.log
python src/smoke.py | tee logs/smoke.log
