"""Prepare YCB-V 52 and 53 without modifying the locked validation inputs."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import prepare_stage4 as validation
else:
    import prepare_stage4 as validation

TARGETS = {
    52: {5: "mustard bottle", 6: "tuna fish can", 11: "pitcher base"},
    53: {4: "tomato soup can", 9: "potted meat can", 13: "bowl"},
}
TEST_RANGE = (193084285, 318032202,
              "23dd67337ab94305899e3ae8c4968b817c08bea49842dfec981a5ed56ad2abea")


def run(cache, out, clicks_path, download):
    if clicks_path.resolve() in (Path("configs/stage4_clicks.json").resolve(),
                                  Path("configs/ycbv_clicks.json").resolve(),
                                  Path("configs/ycbv_reclicks.json").resolve()):
        raise ValueError("Refusing to overwrite an earlier split")
    cache.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(validation.segment(cache, "ycbv-base.zip", download))) as base:
        info = base.read("ycbv/dataset_info.md")
        objects = json.loads(base.read("ycbv/test_targets_bop19.json"))
    # Reuse both immutable converters with only the new scene-specific tables.
    bop = validation.bop
    old = validation.RANGES, validation.TARGETS, bop.QUERIES
    try:
        validation.RANGES = {**validation.RANGES, "ycbv-test": TEST_RANGE}
        validation.TARGETS = bop.QUERIES = TARGETS
        with TemporaryFile(dir=cache) as source:
            for name in ("ycbv-test", "ycbv-tail"):
                source.seek(validation.RANGES[name][0])
                source.write(validation.segment(cache, name, download))
            result = {}
            with ZipFile(source) as archive:
                archive.dataset_info = info
                for sid, queries in TARGETS.items():
                    if {x["obj_id"] for x in objects if x["scene_id"] == sid} != set(queries):
                        raise ValueError(f"Unexpected IDs for scene {sid}")
                    bop.prepare(archive, sid, out, 504)
                    scene = f"ycbv_{sid}"
                    result[scene] = validation.training_points(archive, sid, out / scene)
                    print(scene, "prompts per training camera", [len(v) for v in result[scene].values()])
                    for path in sorted((out / scene / "labels").glob("*.npz")):
                        with np.load(path, allow_pickle=False) as data:
                            empty = data["queries"][~data["masks"].any(axis=(1, 2))]
                            if len(empty):
                                print("No visible pixels, skip scoring", path, empty.tolist())
    finally:
        validation.RANGES, validation.TARGETS, bop.QUERIES = old
    clicks_path.parent.mkdir(parents=True, exist_ok=True)
    clicks_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path(".research/stage4"))
    parser.add_argument("--out", type=Path, default=Path("data/stage4"))
    parser.add_argument("--clicks", type=Path, default=Path("configs/stage4_test_clicks.json"))
    args = parser.parse_args()
    run(args.cache, args.out, args.clicks, args.download)
