"""Read-only public-upload hygiene check. Run on the folder to upload."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


# Exact documentation exports only. Do not allow arbitrary images by directory
# or extension: weights and raw/generated data must remain outside the release.
APPROVED_FIGURES = {
    "docs/assets/training-strategies.png":
        "801ad183de26635d77d8b9b7ad97a1674f51f1e3e74a79d2f77947dfb3b9536d",
    "docs/assets/fidelity-confocal.png":
        "c95615a1c57449c8d0b9b0322812484c29c58e2f94ce486a5963f039b1708c2e",
    "docs/assets/perceptual-widefield.png":
        "b73fbddb273db816cff2c36945d2dc5202e9b28a55ca62a184ecf189aca3c763",
    "docs/assets/fidelity-details.png":
        "3402d54f37959d376d6f287055a1dd327c07fa2d7e8bcaf6de9933d5e1e77e2c",
    "docs/assets/perceptual-details.png":
        "eacac7b2d864f4345a53932e6b0e78ae4101a46b040cd7ac4ecb16f29b310b1d",
}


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
            if rel in APPROVED_FIGURES:
                if p.stat().st_size > 2_000_000:
                    failures.append({"file": rel, "reason": "approved figure exceeds 2 MB"})
                elif hashlib.sha256(p.read_bytes()).hexdigest() != APPROVED_FIGURES[rel]:
                    failures.append({"file": rel, "reason": "approved figure hash mismatch"})
                continue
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
        "docs/assets/README.md",
        "docs/assets/provenance.json",
        "docs/assets/workflow.svg",
        *APPROVED_FIGURES,
    ):
        if not (root / required).is_file():
            failures.append({"file": required, "reason": "required documentation missing"})
    return {
        "checked_files": checked,
        "passed": not failures,
        "failures": failures,
        "scope": "Upload hygiene only, not a complete security or licensing audit",
        "approved_documentation_images": sorted(APPROVED_FIGURES),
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
