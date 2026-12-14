"""Check the original stage-three/four deliveries including restored YCB-V inputs."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from fetch_public import ROOT, manifest as hashes, verify_derived


def verify(manifest, archive=None):
    portable = hashes("provenance/public-content.sha256")
    n = repacked = 0
    for line in (ROOT / manifest).read_text().splitlines():
        digest, relative = line.split("  ", 1)
        if archive and relative in archive.namelist():
            content = archive.read(relative)
        elif relative in {"README.md", "scripts/verify_stage4.py"}:
            content = (ROOT / "provenance/stage4" / relative).read_bytes()
        elif relative.startswith("data/"):
            if not (ROOT / relative).is_file():
                raise SystemExit(f"Missing {relative}. Run python scripts/fetch_public.py ycb first.")
            repacked += verify_derived(ROOT, relative, digest, portable) == "content"
            n += 1
            continue
        else:
            content = (ROOT / relative).read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {relative}")
        n += 1
    print(f"OK {manifest}: {n} entries, {repacked} verified by decoded content")


if __name__ == "__main__":
    with ZipFile(ROOT / "results/stage4/stage3-originals.zip") as old:
        verify("results/stage3/manifest.sha256", old)
    for name in ("protocol", "inputs", "test-inputs", "frozen", "manifest"):
        verify(f"results/stage4/{name}.sha256")
