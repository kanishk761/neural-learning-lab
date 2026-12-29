"""Reconstruct the three archives expected by score.py using local checkpoints."""
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main():
    data = Path(sys.argv[1]).resolve()
    path = Path(__file__).resolve().parent
    dirs = [path.parent / "class-diversity", path.parent / "scalar-vae",
            path.parents[1] / "03-latent-space-geometry" / "global-vs-local"]
    with tempfile.TemporaryDirectory() as tmp:
        bundles = []
        for folder in dirs:
            bundle = Path(tmp) / (folder.name + ".zip")
            with zipfile.ZipFile(bundle, "w") as archive:
                for filename in folder.rglob("*"):
                    if filename.suffix in {".npz", ".csv"}:
                        archive.write(filename, filename.relative_to(folder))
            bundles.append(bundle)
        subprocess.run([sys.executable, "score.py", data, *bundles, "1", "2", "4", "8", "16", "32"],
                       cwd=path, check=True)


if __name__ == "__main__":
    main()
