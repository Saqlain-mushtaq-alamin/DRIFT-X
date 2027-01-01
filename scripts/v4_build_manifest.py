"""Generate results/v4/MANIFEST.json and results/v4_release.zip."""
import os
import sys
import json
import zipfile
import hashlib
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import unittest.mock
sys.modules['cv2'] = unittest.mock.MagicMock()

from driftx.experiment.runner import get_git_commit, get_git_dirty, get_frozen_hash


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    v4_dir = PROJECT_ROOT / "results" / "v4"
    results_dir = PROJECT_ROOT / "results"

    # Identify all files in results/v4/ and v3 CSVs in results/
    files_to_index = []
    for p in sorted(v4_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            files_to_index.append(p)

    for p in sorted(results_dir.glob("*.csv")):
        if p.is_file():
            files_to_index.append(p)

    entries = []
    for p in files_to_index:
        rel_path = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        entries.append({
            "path": rel_path,
            "size_bytes": p.stat().st_size,
            "sha256": compute_sha256(p),
        })

    # Capture pip freeze
    r = subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=subprocess.PIPE, text=True)
    pip_freeze_lines = r.stdout.strip().splitlines()

    manifest = {
        "git_commit": get_git_commit(),
        "git_dirty": get_git_dirty(),
        "frozen_hash": get_frozen_hash(),
        "python_version": sys.version,
        "n_files": len(entries),
        "files": entries,
        "pip_freeze": pip_freeze_lines,
    }

    manifest_path = v4_dir / "MANIFEST.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest written to {manifest_path} ({len(entries)} indexed files)")

    # Zip results/v4/ and v3 CSVs into results/v4_release.zip
    zip_path = results_dir / "v4_release.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # Include manifest
        zf.write(manifest_path, arcname="results/v4/MANIFEST.json")
        for p in files_to_index:
            rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
            zf.write(p, arcname=rel)

    print(f"Zip archive created: {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

