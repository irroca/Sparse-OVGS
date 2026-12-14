"""Restore only the requested public inputs. Never run training or rewrite archived results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
LERF = HF + "/datasets/MinghanQin/lerf_ovs/resolve/dd6993bbbbc75140ca4ff7751466f132b1fb916b/lerf_ovs.zip"
SAM = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
REVS = {"sam2": "2b90b9f5ceec907a1c18123530e92e794ad901a4",
        "vggt": "a288dd0f14786c93483e45524328726ab7b1b4ce"}


def manifest(path):
    return {name: h for h, name in (s.split("  ", 1) for s in (ROOT / path).read_text().splitlines())}


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch at {path}. Existing files are never overwritten.")


def download(url, name, digest, offline):
    dst = ROOT / name
    if not dst.exists() and not offline:
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-all-errors",
                        "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "90",
                        "--proto", "=https", "-C", "-", "-o", str(part), url], check=True)
        try:
            check(part, digest)
        except ValueError:
            part.unlink()
            raise
        os.link(part, dst)
        part.unlink()
    check(dst, digest)
    print("Verified", name, flush=True)


def checkout(name, rev, offline):
    dst = ROOT / "external" / name
    if not dst.exists() and not offline:
        dst.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=dst.parent) as tmp:
            repo = Path(tmp) / name
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            git = ["git", "-C", str(repo)]
            subprocess.run(git + ["remote", "add", "origin",
                                   f"https://github.com/facebookresearch/{name}.git"], check=True)
            subprocess.run(git + ["fetch", "--depth=1", "origin", rev], check=True)
            subprocess.run(git + ["checkout", "-q", "--detach", rev], check=True)
            repo.rename(dst)
    git = ["git", "-C", str(dst)]
    if (subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != rev or
            subprocess.check_output(git + ["status", "--porcelain", "-uno"])):
        raise ValueError(f"Unexpected revision or modified source at {dst}")
    print("Verified", name, rev)


def content_hash(path):
    """Allow lossless PNG repacking and platform rounding in LERF camera matrices."""
    import numpy as np
    from PIL import Image
    h = hashlib.sha256()
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            for key in sorted(arrays.files):
                array = arrays[key]
                if array.dtype.kind == "f":
                    if not np.isfinite(array).all():
                        raise ValueError(path)
                    array = np.rint(array * 1e10).astype("<i8")
                h.update(repr((key, array.shape, array.dtype.str)).encode())
                h.update(array.tobytes())
    else:
        with Image.open(path) as im:
            if path.parent.parent.name.startswith("ycbv_"):
                h.update(repr((im.size, im.mode)).encode())
            h.update(im.convert("RGB").tobytes())
    return h.hexdigest()


def verify_derived(base, name, digest, portable):
    path = base / name
    try:
        check(path, digest)
    except ValueError:
        if name not in portable or content_hash(path) != portable[name]:
            raise
        return "content"
    return "bytes"


def prepare(lerf, ycb, offline, test_only=False):
    # All conversion, including regenerated click JSON and split metadata, is isolated.
    with TemporaryDirectory(dir=ROOT / "cache") as folder:
        work = Path(folder)
        (work / "data").mkdir()
        (work / ".research").symlink_to(ROOT / ".research", target_is_directory=True)

        def run(script, *args):
            subprocess.run([sys.executable, "-B", str(ROOT / script), *args], cwd=work, check=True)

        if lerf:
            (work / "data/lerf_ovs.zip").symlink_to(ROOT / "data/lerf_ovs.zip")
            run("src/prepare.py")
            for scene in ("teatime", "ramen", "figurines", "waldo_kitchen"):
                run("src/resplit.py", scene)
            run("scripts/stage3_sample.py")
            sys.path.insert(0, str(ROOT / "src"))
            from import_views import read_images
            from PIL import Image
            identity = json.loads((ROOT / "results/stage3/runtime/import.json").read_text())
            images = work / "data/stage3/toys6/images"
            images.mkdir(parents=True)
            for i, frame in enumerate(read_images(work / "data/stage3/photos6", identity["files"])):
                Image.fromarray(frame).save(images / f"frame_{i:05d}.png")
        if ycb:
            for script in ("prepare_external", "prepare_stage4", "prepare_stage4_test"):
                run(f"src/{script}.py", *([] if offline else ["--download"]))
            run("src/ycbv_clicks.py")
            run("src/ycbv_clicks.py", "--reclicks")
        elif test_only:
            run("src/prepare_stage4_test.py", *([] if offline else ["--download"]))
        for sub in ("configs", "results"):
            for item in (work / sub).rglob("*.json"):
                rel = item.relative_to(work)
                if item.read_bytes() != (ROOT / rel).read_bytes():
                    raise ValueError(f"Historical metadata differs: {rel}")
        portable = manifest("provenance/public-content.sha256")
        selected = {}
        for name, digest in manifest("provenance/public-derived.sha256").items():
            is_ycb = "/ycbv_" in name
            test_scene = name.startswith(("data/stage4/ycbv_52/", "data/stage4/ycbv_53/"))
            if (ycb if is_ycb else lerf) or (test_only and test_scene):
                verify_derived(work, name, digest, portable)
                if (ROOT / name).exists():
                    verify_derived(ROOT, name, digest, portable)
                selected[name] = digest
        for name, digest in selected.items():
            dst = ROOT / name
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(work / name, dst)
            verify_derived(ROOT, name, digest, portable)
        print("Verified derived inputs:", len(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    groups = ("lerf", "ycb", "models", "vggt", "code")
    parser.add_argument("groups", nargs="+", choices=(*groups, "test", "sam", "all"))
    parser.add_argument("--offline", action="store_true", help="Reuse local sources and disable downloads")
    args = parser.parse_args()
    jobs = set(groups if "all" in args.groups else args.groups)
    for directory in (".research", "cache"):
        (ROOT / directory).mkdir(exist_ok=True)
    if "sam" in jobs and "code" not in jobs:
        checkout("sam2", REVS["sam2"], args.offline)
    if "code" in jobs:
        for name, rev in REVS.items():
            checkout(name, rev, args.offline)
    for name, digest in manifest("checksums.sha256").items():
        if name == "data/lerf_ovs.zip":
            if "lerf" in jobs:
                download(LERF, name, digest, args.offline)
        elif "models" in jobs or ("sam" in jobs and name == "weights/sam2.1_hiera_tiny.pt"):
            url = (HF + "/openai/clip-vit-base-patch16/resolve/main/" + Path(name).name
                   if name.startswith("weights/clip/") else SAM)
            download(url, name, digest, args.offline)
    if "vggt" in jobs:
        if not args.offline:
            subprocess.run([sys.executable, "-B", "scripts/download_vggt.py"], cwd=ROOT, check=True)
        check(ROOT / "weights/vggt.pt", manifest("logs/sha256.txt")["weights/vggt.pt"])
    if jobs & {"lerf", "ycb", "test"}:
        prepare("lerf" in jobs, "ycb" in jobs, args.offline, "test" in jobs)


if __name__ == "__main__":
    main()
