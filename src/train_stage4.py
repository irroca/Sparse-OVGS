"""Run the existing dual objective on the new scenes. No test labels or prompts."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from instance import gaussian_bank, pixel_bank, train


def run(scene):
    source = Path("outputs/stage4") / scene
    data = Path("data/stage4") / scene
    fit = source / "fit/gaussians.pt"
    model = torch.load(fit, weights_only=True, map_location="cuda")
    with np.load(data / "cameras.npz", allow_pickle=False) as cameras:
        ids = model["ids"]
        if (scene != model["scene"] or ids != cameras["train"].tolist() or len(ids) != 6
                or set(ids) & set(cameras["test"]) or len(model["gaussians"][0]) != 60_000):
            raise ValueError("Expected a fixed six-view split and exactly 60,000 Gaussians")
        model["names"] = cameras["names"][ids].tolist()
    if any(x.requires_grad for x in model["gaussians"]):
        raise ValueError("Geometry must be frozen")
    regions = source / "regions"
    for seed in range(3):
        dst = Path("outputs/stage4/ycb6") / scene / f"s{seed}"
        summary = Path("results/stage4/ycb6") / scene / f"s{seed}"
        for folder in dst, summary:
            folder.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        begin = perf_counter()
        bank = pixel_bank(model, regions, np.random.default_rng(seed))
        torch.cuda.synchronize()
        mid = perf_counter()
        extra = gaussian_bank(model, regions, torch.Generator(device="cuda").manual_seed(seed))
        torch.cuda.synchronize()
        end = perf_counter()
        features, _, stats = train(model, bank, "dual", seed, 300, extra=extra)
        torch.save(features.cpu(), dst / "dual.pt")
        stats.update(scene=scene, setting="ycb6", frames=ids, prep_s=mid-begin,
                     gaussian_prep_s=end-mid, valid_regions=[len(ix) for _, ix in extra.values()],
                     regions=[b.shape[1] for b in bank.values()],
                     geometry_sha256=hashlib.sha256(fit.read_bytes()).hexdigest(),
                     feature_sha256=hashlib.sha256((dst / "dual.pt").read_bytes()).hexdigest())
        (summary / "dual.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
        print(scene, seed, "saved", dst / "dual.pt", "train_s", stats["train_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["ycbv_50", "ycbv_51"])
    run(parser.parse_args().scene)
