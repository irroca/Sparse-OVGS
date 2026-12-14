"""Make a standalone local Git bundle from the frozen project allowlist without touching the working index."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = (
    "RESTORE.md", ".gitattributes", "scripts/fetch_public.py", "scripts/replay_scores.py",
    "scripts/verify_archive.py", "scripts/create_bundle.py", "scripts/reproduce_test.py",
    "provenance/stage4/README.md", "provenance/stage4/scripts/verify_stage4.py",
    "provenance/checkpoint-paths.csv", "provenance/deliveries.csv", "provenance/experiment.sha256",
    "provenance/observed.lock", "provenance/original-stage4-models.sha256", "provenance/platform.txt",
    "provenance/prior-versions.zip", "provenance/public-derived.sha256", "provenance/public-content.sha256",
    "provenance/smoke.log", "provenance/tests.log", "provenance/tensors.jsonl", "provenance/score-comparison.log",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    target = parser.parse_args().target.absolute()
    if target.exists() or not target.parent.is_dir():
        parser.error("Choose a new file in an existing directory")
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/verify_archive.py")], check=True)
    frozen = (ROOT / "provenance/experiment.sha256").read_text().splitlines()
    files = set(EXTRAS) | {s.split("  ", 1)[1] for s in frozen}
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    with TemporaryDirectory(dir=target.parent) as tmp:
        repo = Path(tmp) / "archive"
        bundle = Path(tmp) / "snapshot.bundle"
        repo.mkdir()

        def git(*args):
            subprocess.run(["git", *args], cwd=repo, env=env, check=True)

        for name in sorted(files):
            src = ROOT / name
            if not src.resolve().is_relative_to(ROOT) or src.is_symlink():
                raise ValueError(name)
            if name.startswith(("external/", "weights/", ".research/", ".cache/", "cache/")):
                raise ValueError(name)
            if name.startswith("data/") and name not in {
                f"data/stage3/{scene}/{file}" for scene in ("toys6", "toys6_verify")
                for file in ("import.json", "cameras.npz")
            }:
                raise ValueError(name)
            dest = repo / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        git("init", "-q", "-b", "main")
        # Only explicitly selected files are present. The training .gitignore remains effective for future runs.
        git("add", "--force", "--all")
        git("-c", "user.name=Sparse OVGS Archive", "-c", "user.email=archive@localhost",
            "commit", "-q", "-m", "Archive sparse OVGS experiments, trained models and offline verification")
        git("bundle", "create", str(bundle), "--all")
        git("bundle", "verify", str(bundle))
        os.link(bundle, target)
        print(f"Saved {len(files)} files in {target}")


if __name__ == "__main__":
    main()
