"""Recompute stage-four scores directly from frozen prompt evidence and learned features."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from condition import conditioned
from support import methods


def features(key):
    if key.startswith("old"):
        return Path("stage3") / key / "figurines"
    return Path("stage3" if key in ("ycbv_48", "ycbv_49") else "stage4") / "ycb6" / key


def load(path):
    return torch.load(path, weights_only=True, map_location="cuda")


@torch.no_grad()
def replay(outputs, destination, compare, scenes=None):
    cache = outputs / "stage4/predictions"
    count = fields = 0
    for key in scenes or ["old6", "old12", *(f"ycbv_{i}" for i in range(48, 54))]:
        code = [load(outputs / features(key) / f"s{i}/dual.pt") for i in range(3)]
        for view in range(1 if key.startswith("old") else 6):
            item = load(cache / key / f"input{view}.pt")
            n, d, g, e = (item[k] for k in ("n", "d", "g", "e"))
            for seed, z in enumerate(code):
                p, b = conditioned(z, n, d)
                scores = methods(n, d, p, b, g, e)
                name = Path(key) / f"v{view}_s{seed}.pt"
                if not all(torch.isfinite(x).all() for x in scores.values()):
                    raise ValueError(f"Non-finite scores in {name}")
                if compare:
                    queries, saved = load(cache / name)
                    if queries != item["queries"] or saved.keys() != scores.keys():
                        raise ValueError(f"Schema mismatch in {name}")
                    for method, values in scores.items():
                        if not torch.equal(values, saved[method]):
                            raise ValueError(f"Score mismatch in {name} / {method}")
                if destination:
                    target = destination / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as f:
                        torch.save((item["queries"], scores), f)
                count += 1
                fields += len(scores)
    print(f"{count} predictions, {fields} score tensors, exact comparison = {compare}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--write", type=Path, help="New directory for the eight scene folders")
    parser.add_argument("--compare", action="store_true", help="Compare against original prediction cache")
    args = parser.parse_args()
    if args.write and args.write.exists():
        parser.error("Use a new target directory to protect existing scores")
    replay(args.outputs, args.write, args.compare)
