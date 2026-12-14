"""Render the two locked YCB-V test scenes from the archived models in a fresh run directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("ycbv_52", "ycbv_53")
sys.path.insert(0, str(ROOT / "src"))
from stage3_report import groups, read


def compare(folder, *, strict=True):
    rows = []
    errors = {}
    differences = []
    for scene in SCENES:
        rel = Path("results/stage4") / scene / "pairs.csv"
        actual, original = read(folder / rel), read(ROOT / rel)
        keys = ("scene", "seed", "source", "query", "frame", "method", "budget")

        def index(records):
            return {tuple(r[k] for k in keys): r for r in records}

        observed, expected = index(actual), index(original)
        if len(actual) != 8100 or len(observed) != 8100 or observed.keys() != expected.keys():
            raise ValueError(f"Unexpected observations for {scene}")
        changed = [k for k in expected if observed[k] != expected[k]]
        errors[scene] = len(changed)
        for k in changed:
            before, after = expected[k], observed[k]
            fields = {field: [before[field], after[field]] for field in before
                      if before[field] != after[field]}
            differences.append({"key": dict(zip(keys, k)), "archived_vs_replayed": fields})
        rows.extend(actual)
    # Use the same scene-then-seed averaging order as src/stage4_report.py.
    by_scene = groups(rows, ["method", "budget", "seed", "scene"], ["iou"])
    by_seed = groups(by_scene, ["method", "budget", "seed"], ["iou"])
    summary = groups(by_seed, ["method", "budget"], ["iou"])
    scores = {r["method"]: r["iou"] for r in summary if r["budget"] == "free"}
    reference = {r["method"]: float(r["iou"]) for r in read(ROOT / "results/stage4/summary.csv")
                 if r["split"] == "test" and r["budget"] == "free"}
    iou_changes = [d for d in differences if "iou" in d["archived_vs_replayed"]]
    ap_changes = [abs(float(old) - float(new)) for d in differences
                  for old, new in [d["archived_vs_replayed"].get("ap", (None, None))] if old is not None]
    main_changes = sum(d["key"]["budget"] == "free" for d in iou_changes)
    report = dict(rows=len(rows), different_rows=errors, test_iou=scores, archived_iou=reference,
                  different_ap=len(ap_changes), max_ap_delta=max(ap_changes, default=0),
                  different_iou=len(iou_changes), different_free_iou=main_changes)
    if differences:
        (folder / "differences.json").write_text(json.dumps(differences, indent=2) + "\n")
        print("Row-level differences:", folder / "differences.json")
        print("Changed AP values:", len(ap_changes), "max delta:", report["max_ap_delta"])
        print("Changed IoU values:", len(iou_changes), "of which fixed threshold:", main_changes)
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for method in ("direct", "dual", "spatial", "supported"):
        print(f"{method:12s} {scores[method]:.4%}  archived {reference[method]:.4%}")
    if scores != reference or main_changes or (strict and differences):
        raise SystemExit(f"Replay differs from the archive. Inspect {folder / 'comparison.json'}")
    if differences:
        print("All fixed-threshold IoUs match. Full records differ.")
    else:
        print(f"Matched {len(rows)} rows, including budget variants.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam", action="store_true", help="Recompute clicks from RGB with SAM 2.1")
    parser.add_argument("--offline", action="store_true", help="Do not fetch missing public resources")
    parser.add_argument("--strict", action="store_true", help="Require exact records even when running SAM")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O so all evaluation checks are active")
    import torch
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required. For CPU replay use scripts/verify_archive.py --tables")
    from fetch_public import check, manifest, verify_derived
    expected = manifest("provenance/public-derived.sha256")
    inputs = {p: h for p, h in expected.items() if p.startswith(tuple(f"data/stage4/{s}/" for s in SCENES))}
    if len(inputs) != 40:
        raise ValueError("Unexpected test manifest")
    jobs = [] if all((ROOT / p).is_file() for p in inputs) else ["test"]
    if args.sam:
        jobs.append("sam")
    if jobs:
        subprocess.run([sys.executable, "-B", "scripts/fetch_public.py", *jobs,
                        *(["--offline"] if args.offline else [])], check=True, cwd=ROOT)
    portable = manifest("provenance/public-content.sha256")
    for path, digest in inputs.items():
        verify_derived(ROOT, path, digest, portable)
    for path, digest in manifest("provenance/experiment.sha256").items():
        if (path.startswith(("outputs/stage4/", "src/")) or path == "configs/stage4_test_clicks.json"
                or path in {f"results/stage4/{s}/pairs.csv" for s in SCENES}
                or path == "results/stage4/summary.csv"):
            check(ROOT / path, digest)

    (ROOT / "cache").mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="test-", dir=ROOT / "cache"))
    print("Run directory", folder, flush=True)
    for name in ("data", "configs", *(("external", "weights") if args.sam else ())):
        (folder / name).symlink_to(ROOT / name, target_is_directory=True)
    base = folder / "outputs/stage4"
    base.mkdir(parents=True)
    for name in (*SCENES, "ycb6"):
        (base / name).symlink_to(ROOT / "outputs/stage4" / name, target_is_directory=True)
    for scene in SCENES:
        (folder / "results/stage4" / scene).mkdir(parents=True)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / "cache/torch_extensions"))
    os.environ.setdefault("MAX_JOBS", "4")
    if args.sam:
        subprocess.run([sys.executable, "-B", str(ROOT / "src/stage4_predict.py"), *SCENES],
                       cwd=folder, check=True)
    else:
        from replay_scores import replay
        replay(ROOT / "outputs", base / "predictions", False, SCENES)
    subprocess.run([sys.executable, "-B", str(ROOT / "src/stage4_eval.py"), *SCENES],
                   cwd=folder, check=True)
    compare(folder, strict=args.strict or not args.sam)


if __name__ == "__main__":
    main()
