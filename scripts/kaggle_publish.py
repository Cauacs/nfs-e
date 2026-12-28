#!/usr/bin/env python3
"""Stage an allowlisted code snapshot, publish it, or save the Kaggle notebook.

Uses the Kaggle CLI in the current Python environment. Never stages resources,
credentials, virtualenvs, generated datasets, or notebook outputs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "build" / "kaggle-code"
DATASET_ID = "causene/nfse-code"


STAGED_SCRIPTS: tuple[str, ...] = (
    "train_functiongemma.py",
    "merge_and_export.py",
    "compare_mitigation_levers.py",
    "benchmark_serving.py",
)


def stage() -> Path:
    files = [ROOT / name for name in ("pyproject.toml", "requirements.txt", "README.md")]
    files += sorted((ROOT / "src" / "nfse").glob("*.py"))
    scripts = [ROOT / "scripts" / name for name in STAGED_SCRIPTS]
    files.extend(scripts)
    if not (ROOT / "src" / "nfse" / "__init__.py").is_file():
        raise FileNotFoundError("Missing nfse package")
    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True)
    hashes = {}
    with zipfile.ZipFile(STAGING / "nfse-code.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            hashes[name] = hashlib.sha256(content).hexdigest()
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    # Kaggle's dataset uploader skips nested directories by default; stage root copies.
    for script_path in scripts:
        shutil.copy2(script_path, STAGING / script_path.name)
    manifest = {"sha256": hashes}
    metadata = {
        "id": DATASET_ID,
        "title": "NFS-e FunctionGemma code",
        "subtitle": "Versioned Python modules for the NFS-e notebook",
        "description": "Code-only snapshot for the private NFS-e FunctionGemma notebook. "
                       "No model weights or municipal data. All rights reserved; "
                       "no additional source-code license is granted by this upload.",
        "licenses": [{"name": "other"}],
    }
    for name, value in (("dataset-metadata.json", metadata), ("source-manifest.json", manifest)):
        (STAGING / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(f"Staged {len(files)} source files in {STAGING}", flush=True)
    return STAGING


def kaggle(*args):
    subprocess.run([sys.executable, "-m", "kaggle", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "create", "version", "push"))
    parser.add_argument("--message", default="Update NFS-e code snapshot")
    args = parser.parse_args()
    if args.action == "push":
        # Save/attach without spending compute or launching the full evaluation.
        kaggle("kernels", "push", "-p", str(ROOT), "--no-run")
        return
    path = stage()
    if args.action == "create":
        # Kaggle datasets are private by default; deliberately omit --public.
        kaggle("datasets", "create", "-p", str(path))
    elif args.action == "version":
        kaggle("datasets", "version", "-p", str(path), "-m", args.message)


if __name__ == "__main__":
    main()
