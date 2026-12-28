"""Measured paired-image preparation; no automatic specimen splitting."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, shift
from skimage.registration import phase_cross_correlation
from skimage.transform import resize

from .data import read_manifest
from .io import new_directory, normalize, read_gray, sha256, write_csv, write_json, write_u16


def robust_unit(image):
    low, high = np.percentile(image, [1, 99.8])
    if high <= low:
        raise ValueError("Registration image has insufficient intensity variation")
    return normalize(image, low, high)


def estimate_shift(low, high):
    high_on_low = resize(high, low.shape, order=1, anti_aliasing=True, preserve_range=True).astype(
        np.float32
    )
    fixed = gaussian_filter(robust_unit(low), 0.7)
    moving = gaussian_filter(robust_unit(high_on_low), 0.7)
    delta, _, _ = phase_cross_correlation(fixed, moving, upsample_factor=10, normalization=None)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite registration shift")
    return delta


def adapt_lq(low, shape, delta):
    aligned = shift(
        low.astype(np.float32), -np.asarray(delta), order=3, mode="reflect", prefilter=True
    )
    return cv2.resize(aligned, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def run(args):
    if not np.isfinite(args.max_shift) or args.max_shift < 0:
        raise ValueError("max_shift must be finite and nonnegative")
    rows = read_manifest(args.manifest)
    by_id = {r["pair_id"]: r for r in rows}
    shifts, source_rows = {}, []
    # Detect byte-identical source images across splits, even under different filenames.
    hashes = defaultdict(set)
    for row in rows:
        item = {k: row[k] for k in ("pair_id", "marker", "field_id", "group_id", "split")}
        for key in ("lq", "gt"):
            digest = sha256(row[key])
            hashes[digest].add(row["split"])
            item[key + "_sha256"] = digest
        source_rows.append(item)
    if any(len(s) > 1 for s in hashes.values()):
        raise ValueError("Byte-identical source images occur across splits")
    for row in rows:
        driver_id = row.get("registration_driver") or row["pair_id"]
        if driver_id not in by_id:
            raise ValueError(f"Missing registration driver {driver_id}")
        driver = by_id[driver_id]
        if (driver["field_id"], driver["split"]) != (row["field_id"], row["split"]):
            raise ValueError("Registration driver must belong to the same field and split")
        if driver_id not in shifts:
            low, high = read_gray(driver["lq"]), read_gray(driver["gt"])
            delta = estimate_shift(low, high) if args.registration == "translation" else np.zeros(2)
            if np.linalg.norm(delta) > args.max_shift:
                raise ValueError(f"Shift exceeds --max-shift for {driver_id}; inspect registration")
            shifts[driver_id] = (delta, low.shape, high.shape)

    def pair(row):
        low, high = read_gray(row["lq"]), read_gray(row["gt"])
        delta, driver_low_shape, driver_high_shape = shifts[
            row.get("registration_driver") or row["pair_id"]
        ]
        if low.shape != driver_low_shape or high.shape != driver_high_shape:
            raise ValueError("Channels sharing registration must have matching grids")
        if any(n % 4 for n in high.shape):
            raise ValueError("Reference dimensions must be divisible by four; no silent cropping")
        if low.dtype != np.uint16 or high.dtype != np.uint16:
            raise ValueError("Preparation expects measured uint16 pairs")
        return adapt_lq(low, (high.shape[0] // 4, high.shape[1] // 4), delta), high

    samples = defaultdict(lambda: {"lq": [], "gt": []})
    for row in rows:
        if row["split"] == "train":
            low, high = pair(row)
            samples[row["marker"]]["lq"].append(low[::2, ::2].ravel())
            samples[row["marker"]]["gt"].append(high[::8, ::8].ravel())
    limits = {}
    for marker in {r["marker"] for r in rows}:
        if marker not in samples:
            raise ValueError(f"No training rows for normalization of {marker}")
        limits[marker] = {}
        for domain in ("lq", "gt"):
            lo, hi = np.percentile(
                np.concatenate(samples[marker][domain]).astype(np.float32), [0.1, 99.9]
            )
            if hi <= lo:
                raise ValueError(f"No usable training signal: {marker}/{domain}")
            limits[marker][domain] = {
                "low_value": float(lo),
                "high_value": float(hi),
                "low_percentile": 0.1,
                "high_percentile": 99.9,
            }
    out = new_directory(args.output)
    manifest, registration = [], []
    for row in rows:
        low, high = pair(row)
        item = {k: row[k] for k in ("pair_id", "marker", "field_id", "group_id", "split")}
        for domain, image in (("lq", low), ("gt", high)):
            rel = Path(row["marker"]) / row["split"] / domain / (row["pair_id"] + ".png")
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            lim = limits[row["marker"]][domain]
            write_u16(out / rel, normalize(image, lim["low_value"], lim["high_value"]))
            item[domain] = rel.as_posix()
        manifest.append(item)
        driver_id = row.get("registration_driver") or row["pair_id"]
        delta = shifts[driver_id][0]
        registration.append(
            {
                "pair_id": row["pair_id"],
                "driver": driver_id,
                "high_to_low_shift_y": float(delta[0]),
                "high_to_low_shift_x": float(delta[1]),
                "reference_modified": False,
            }
        )
    write_csv(out / "manifest.csv", manifest)
    write_csv(out / "source_hashes.csv", source_rows)
    write_csv(out / "registration.csv", registration)
    write_json(out / "normalization.json", limits)
    write_json(
        out / "preparation.json",
        {
            "registration": args.registration,
            "scale": 4,
            "manifest_sha256": sha256(args.manifest),
            "normalization_fit_partition": "train only",
            "reference_warped": False,
            "warning": "Same field of view must be verified by the user. Translation does not fix distortion. Group labels require acquisition records; this check cannot establish specimen independence.",
        },
    )
    print(f"Prepared {len(rows)} pairs in {out}")
