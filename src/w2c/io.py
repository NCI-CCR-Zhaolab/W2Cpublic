"""Explicit intensity handling and create-only output utilities."""

import csv
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import tifffile


def read_gray(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.suffix.lower() in {".tif", ".tiff"}:
        image = tifffile.imread(path)
    elif path.suffix.lower() == ".png":
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    else:
        raise ValueError("Use a single-channel PNG or single-plane TIFF")
    if image is None:
        raise OSError(f"Cannot decode {path}")
    if image.ndim != 2 or min(image.shape) < 1:
        raise ValueError(
            f"Expected one 2D grayscale plane, got {image.shape}; select a channel first"
        )
    if image.dtype not in (
        np.dtype("uint8"),
        np.dtype("uint16"),
        np.dtype("float32"),
        np.dtype("float64"),
    ):
        raise ValueError(f"Unsupported dtype {image.dtype}")
    if not np.isfinite(image).all():
        raise ValueError("Image contains non-finite values")
    return image


def unit_image(image):
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Floating-point images must already be normalized to [0,1]")
    return image.astype(np.float32)


def normalize(image, low, high):
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("Normalization limits must be finite, with high > low")
    return np.clip((image.astype(np.float32) - low) / (high - low), 0, 1)


def new_directory(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to reuse output directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_u16(path, image):
    path = Path(path)
    if not np.isfinite(image).all() or image.ndim != 2:
        raise ValueError("Output must be a finite 2D array")
    array = np.round(np.clip(image, 0, 1) * 65535).astype(np.uint16)
    if path.suffix.lower() not in {".png", ".tif", ".tiff"}:
        raise ValueError("Output must be PNG or TIFF")
    # Exclusive creation prevents overwriting inputs, symlinks, or prior results.
    with path.open("xb") as handle:
        if path.suffix.lower() == ".png":
            ok, encoded = cv2.imencode(".png", array, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not ok:
                raise OSError("PNG encoder failed")
            handle.write(encoded.tobytes())
        else:
            tifffile.imwrite(handle, array, metadata={"axes": "YX"})


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    with Path(path).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def environment():
    import importlib.metadata
    import torch

    packages = {}
    for name in ("torch", "numpy", "scipy", "scikit-image", "opencv-python-headless", "tifffile"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed under this distribution name"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "cuda_runtime": torch.version.cuda,
    }
