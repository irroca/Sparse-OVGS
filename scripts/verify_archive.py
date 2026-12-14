"""Verify the portable project and optionally rebuild tables in an isolated folder."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "provenance"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(name):
    rows = (META / name).read_text().splitlines()
    data = {k: h for h, k in (r.split("  ", 1) for r in rows)}
    require(len(data) == len(rows), f"Duplicate entry in {name}")
    return data


def verify():
    frozen = manifest("experiment.sha256")
    require(len(frozen) == 1712, "Incomplete experiment manifest")
    failed = []
    for rel, expected in frozen.items():
        # The project landing page and the verifier have newer Git versions.
        path = (META / "stage4" if rel in {"README.md", "scripts/verify_stage4.py"} else ROOT) / rel
        if not path.is_file() or digest(path) != expected:
            failed.append(rel)
        elif path.suffix in (".pt", ".npz", ".zip"):
            with ZipFile(path) as z:
                require(z.testzip() is None, f"CRC failure in {rel}")
                if path.suffix == ".pt":
                    require(any(n.endswith("/data.pkl") for n in z.namelist()), rel)
    require(not failed, f"{len(failed)} missing or changed files, first entries: {failed[:8]}")
    tensors = [json.loads(r) for r in (META / "tensors.jsonl").read_text().splitlines()]
    require({r["path"]: r["sha256"] for r in tensors} ==
            {p: h for p, h in frozen.items() if p.endswith(".pt")}, "Tensor inventory mismatch")
    kinds = collections.Counter(r["kind"] for r in tensors)
    require(kinds == dict(gaussians=43, feature=105, evidence=38, control=23), kinds)
    with (META / "checkpoint-paths.csv").open(newline="") as f:
        models = list(csv.DictReader(f))
    core = {r["expected_project_relative_path"] for r in models}
    require(len(models) == len(core) == 146, "Incomplete model index")
    require(core == {r["path"] for r in tensors if r["kind"] in ("gaussians", "feature")
                     and "toys6_verify" not in r["path"]}, "Incomplete trained model set")
    for row in models:
        require(row["training_record"] in frozen, row["training_record"])
    old = manifest("original-stage4-models.sha256")
    require(len(old) == 16 and all(frozen[k] == v for k, v in old.items()), "Historical model hash mismatch")
    print("SHA-256 and CRC verified.", len(frozen), "archived files, 146 primary models.")
    print("All PyTorch files by role:", dict(kinds))
    # The offline clone includes hashes for publicly regenerable inputs, never their bytes.
    public = manifest("public-derived.sha256")
    archived = deferred = 0
    with ZipFile(META / "prior-versions.zip") as z, (META / "deliveries.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            rel, source = row["path"], row["source"]
            if source.startswith("prior-versions.zip!"):
                actual = hashlib.sha256(z.read(source.split("!", 1)[1])).hexdigest()
            elif rel in frozen:
                actual = frozen[rel]
            else:
                require(rel in public and public[rel] == row["sha256"], rel)
                deferred += 1
                continue
            require(actual == row["sha256"], f"Historical mismatch in {rel}")
            archived += 1
    require(archived + deferred == 1364, "Incomplete historical delivery index")
    print("Historical entries verified:", archived, "public input digests only:", deferred)


def replay(include_first):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for sub in ("src", "results"):
            shutil.copytree(ROOT / sub, work / sub)
        results = work / "results"
        tables = [p for stage in (2, 3, 4) for p in (results / f"stage{stage}").glob("*.csv")
                  if p.name not in ("diagnostic.csv", "timing.csv")]
        tables.append(results / "stage2/overview.json")
        if include_first:
            tables.extend(results.glob("*.csv"))
            for scene in ("teatime", "ramen", "figurines", "waldo_kitchen"):
                prep = work / "data/prepared" / scene
                prep.mkdir(parents=True)
                shutil.copyfile(results / scene / "split.json", prep / "split.json")
                for run in (results / scene).glob("*_s*_d*"):
                    out = work / "outputs" / scene / run.name
                    out.mkdir(parents=True)
                    for name in ("fit.json", "summary.json"):
                        shutil.copyfile(run / name, out / name)
        require(len(tables) == (34 if include_first else 32), "Unexpected table count")
        for path in tables:
            path.unlink()

        def run(*args):
            subprocess.run([sys.executable, "-B", *args], cwd=work, check=True)

        if include_first:
            run("-c", "import sys; sys.path.insert(0, 'src'); import report; report.collect()")
        for name in ("subset_report", "stage2_report", "stage3_report", "stage4_report"):
            run(f"src/{name}.py")
        for path in tables:
            require(path.read_bytes() == (ROOT / path.relative_to(work)).read_bytes(), path)
        print(f"{len(tables)} tables regenerated and byte-identical.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", action="store_true", help="Rebuild 32 tables using Python alone")
    parser.add_argument("--all-tables", action="store_true", help="Also rebuild stage 1 with NumPy, Pillow and OpenCV")
    options = parser.parse_args()
    verify()
    if options.tables or options.all_tables:
        require(__debug__, "Use Python without -O to enable all consistency checks")
        replay(options.all_tables)
