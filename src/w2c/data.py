"""Paired data with explicit marker and group boundaries."""

import csv
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import read_gray, unit_image


def read_manifest(path):
    path = Path(path).resolve()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"pair_id", "marker", "field_id", "group_id", "split", "lq", "gt"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest needs nonempty rows with columns {sorted(required)}")
    seen = set()
    groups, fields, paths = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in required):
            raise ValueError("Required manifest fields cannot be empty")
        for key in row:
            if isinstance(row[key], str):
                row[key] = row[key].strip()
        for key in ("pair_id", "marker"):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", row[key]):
                raise ValueError(f"Unsafe {key}: use letters, digits, underscores, dashes or dots")
        if row["pair_id"] in seen:
            raise ValueError("pair_id must be unique across the manifest")
        seen.add(row["pair_id"])
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        groups[row["group_id"]].add(row["split"])
        fields[row["field_id"]].add(row["split"])
        for key in ("lq", "gt"):
            resolved = (path.parent / row[key]).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(resolved)
            paths[str(resolved)].add(row["split"])
            row[key] = str(resolved)
        if row["lq"] == row["gt"]:
            raise ValueError("Input and reference must be separate files")
    for label, mapping in (("group", groups), ("field", fields), ("image path", paths)):
        if any(len(splits) > 1 for splits in mapping.values()):
            raise ValueError(f"A {label} occurs in more than one split")
    return rows


class PairedDataset(Dataset):
    def __init__(self, rows, crop_size=None, augment=False):
        if not rows or len({r["marker"] for r in rows}) != 1:
            raise ValueError("Each training/validation dataset must contain exactly one marker")
        self.rows, self.crop_size, self.augment = rows, crop_size, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        lq, gt = unit_image(read_gray(row["lq"])), unit_image(read_gray(row["gt"]))
        if gt.shape != (4 * lq.shape[0], 4 * lq.shape[1]):
            raise ValueError(f"Not a prepared 4x pair: {row['pair_id']}")
        if self.crop_size:
            n = self.crop_size
            if min(lq.shape) < n:
                raise ValueError("Input is smaller than the requested training patch")
            y, x = random.randint(0, lq.shape[0] - n), random.randint(0, lq.shape[1] - n)
            lq, gt = lq[y : y + n, x : x + n], gt[4 * y : 4 * (y + n), 4 * x : 4 * (x + n)]
        if self.augment:
            # Same paired flips and transpose used by BasicSR augmentation.
            if random.random() < 0.5:
                lq, gt = lq[:, ::-1], gt[:, ::-1]
            if random.random() < 0.5:
                lq, gt = lq[::-1, :], gt[::-1, :]
            if random.random() < 0.5:
                lq, gt = lq.T, gt.T
        return {
            "lq": torch.from_numpy(np.ascontiguousarray(lq))[None].repeat(3, 1, 1),
            "gt": torch.from_numpy(np.ascontiguousarray(gt))[None].repeat(3, 1, 1),
            "pair_id": row["pair_id"],
        }
