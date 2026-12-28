"""Per-field scoring of normalized, registered pairs without silent repairs."""

import csv
from pathlib import Path

from .io import environment, new_directory, read_gray, sha256, unit_image, write_csv, write_json
from .metrics import metrics


def run(args):
    manifest = Path(args.manifest).resolve()
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        entries = list(csv.DictReader(handle))
    required = {"pair_id", "marker", "field_id", "group_id", "method", "reference", "prediction"}
    if not entries or not required.issubset(entries[0]):
        raise ValueError(f"Evaluation manifest requires {sorted(required)}")
    for entry in entries:
        if any(not isinstance(entry.get(k), str) or not entry[k].strip() for k in required):
            raise ValueError("Evaluation identifiers and paths must be nonempty")
        for key in required:
            entry[key] = entry[key].strip()
    methods = {r["method"] for r in entries}
    sets = {method: {r["pair_id"] for r in entries if r["method"] == method} for method in methods}
    if len({frozenset(s) for s in sets.values()}) != 1:
        raise ValueError(
            "Methods have different evaluated pair sets; fix the manifest before scoring"
        )
    seen, reference_by_pair = set(), {}
    results = []
    for entry in entries:
        key = (entry["pair_id"], entry["method"])
        if key in seen:
            raise ValueError("Duplicate pair_id/method row")
        seen.add(key)
        ref = (manifest.parent / entry["reference"]).resolve()
        pred = (manifest.parent / entry["prediction"]).resolve()
        ref_hash = sha256(ref)
        identity = (ref_hash, entry["marker"], entry["field_id"], entry["group_id"])
        if (
            entry["pair_id"] in reference_by_pair
            and reference_by_pair[entry["pair_id"]] != identity
        ):
            raise ValueError("Methods must use the same reference and identifiers for a pair")
        reference_by_pair[entry["pair_id"]] = identity
        score = metrics(unit_image(read_gray(ref)), unit_image(read_gray(pred)), args.border)
        results.append(
            {k: entry[k] for k in ("pair_id", "marker", "field_id", "group_id", "method")}
            | {"reference_sha256": ref_hash, "prediction_sha256": sha256(pred)}
            | score
        )
    out = new_directory(args.output)
    write_csv(out / "per_field_metrics.csv", results)
    write_json(
        out / "evaluation.json",
        {
            "manifest_sha256": sha256(manifest),
            "rows": len(results),
            "methods": sorted(methods),
            "crop_border_hr_pixels": args.border,
            "data_range": 1,
            "ssim": "skimage: 7x7 uniform windows, sample covariance; full scored field",
            "foreground": "reference-derived Otsu threshold with floor 1/65535",
            "undefined_scores": "NaN in CSV; positive infinite PSNR means exact pixel match",
            "scope": "image fidelity, not cell matching or a direct optical-resolution estimate",
            "environment": environment(),
        },
    )
    print(f"Scored {len(results)} method-field rows in {out}")
