"""Read-only public-upload hygiene check. Run on the folder to upload."""

import argparse
import json
import os
import re
from pathlib import Path


def check(root):
    failures, checked = [], 0
    excluded = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
    forbidden = {
        ".pth",
        ".pt",
        ".ckpt",
        ".safetensors",
        ".onnx",
        ".h5",
        ".hdf5",
        ".state",
        ".pkl",
        ".pickle",
        ".bin",
        ".tif",
        ".tiff",
        ".czi",
        ".nd2",
        ".png",
        ".jpg",
        ".jpeg",
        ".npy",
        ".npz",
        ".docx",
        ".pptx",
        ".ipynb",
        ".zip",
        ".tar",
        ".gz",
        ".log",
        ".err",
        ".out",
    }
    private_prefixes = ["/" + part + "/" for part in ("mnt", "home", "scratch", "gridftp")]
    secrets = [
        re.compile(r"gh[pousr]_" + r"[A-Za-z0-9]{30,}"),
        re.compile(r"github_pat_" + r"[A-Za-z0-9_]{40,}"),
        re.compile(r"-----BEGIN " + r"(?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    ]
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            p = Path(directory) / name
            if p.is_symlink():
                failures.append({"file": str(p.relative_to(root)), "reason": "symlink"})
        dirs[:] = [d for d in dirs if d not in excluded and not d.endswith(".egg-info")]
        for name in names:
            p = Path(directory) / name
            rel = str(p.relative_to(root))
            if p.is_symlink():
                continue
            checked += 1
            if p.suffix.lower() in forbidden or name == ".env" or name.startswith(".env."):
                failures.append(
                    {"file": rel, "reason": "data, weight, private artifact or secret file"}
                )
                continue
            if p.stat().st_size > 2_000_000:
                failures.append({"file": rel, "reason": "unexpected file larger than 2 MB"})
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                failures.append({"file": rel, "reason": "unexpected binary file"})
                continue
            if any(prefix in text for prefix in private_prefixes):
                failures.append({"file": rel, "reason": "lab-specific absolute path"})
            if any(pattern.search(text) for pattern in secrets):
                failures.append({"file": rel, "reason": "possible credential"})
    for required in (
        "README.md",
        "LICENSE",
        "models/README.md",
        "THIRD_PARTY_NOTICES.md",
        "licenses/BasicSR-Apache-2.0.txt",
        "licenses/Real-ESRGAN-BSD-3-Clause.txt",
    ):
        if not (root / required).is_file():
            failures.append({"file": required, "reason": "required documentation missing"})
    return {
        "checked_files": checked,
        "passed": not failures,
        "failures": failures,
        "scope": "Upload hygiene only, not a complete security or licensing audit",
        "excluded_generated_directories": sorted(excluded),
        "upload_instruction": "Upload source files, not excluded local environments or build products",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = check(args.root.resolve())
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
