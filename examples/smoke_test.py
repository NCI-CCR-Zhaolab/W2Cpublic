"""Run a tiny complete workflow with generated data and random initialization.

This tests software only. It does not demonstrate biological image quality.
All generated images, weights and outputs go into the new directory you specify.
"""

import argparse
import json

import numpy as np
import torch
import yaml

from w2c.cli import main as w2c
from w2c.io import new_directory, write_csv, write_u16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    args = parser.parse_args()
    root = new_directory(args.output).resolve()
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    rows = []
    for i, split in enumerate(("train", "val", "test")):
        low = rng.random((24, 24), dtype=np.float32) * 0.5
        high = np.repeat(np.repeat(low, 4, axis=0), 4, axis=1)
        write_u16(root / f"{split}_low.png", low)
        write_u16(root / f"{split}_high.png", high)
        rows.append(
            dict(
                pair_id=split,
                marker="synthetic",
                field_id=f"field_{i}",
                group_id=f"synthetic_group_{i}",
                split=split,
                lq=f"{split}_low.png",
                gt=f"{split}_high.png",
            )
        )
    write_csv(root / "raw.csv", rows)
    w2c(
        [
            "prepare",
            "--manifest",
            str(root / "raw.csv"),
            "--registration",
            "none",
            "--output",
            str(root / "prepared"),
        ]
    )
    config = dict(
        seed=1,
        steps=2,
        batch_size=1,
        lr_patch_size=8,
        learning_rate=0.0002,
        betas=[0.9, 0.99],
        ema_decay=0.999,
        lr_milestones=[2],
        lr_gamma=0.5,
        validation_every=1,
        crop_border=16,
        workers=0,
        log_every=1,
        network=dict(num_feat=4, num_block=1, num_grow_ch=2),
    )
    with (root / "synthetic_config.yaml").open("x") as handle:
        yaml.safe_dump(config, handle)
    w2c(
        [
            "train",
            "--manifest",
            str(root / "prepared/manifest.csv"),
            "--config",
            str(root / "synthetic_config.yaml"),
            "--marker",
            "synthetic",
            "--from-scratch",
            "--device",
            args.device,
            "--output",
            str(root / "run"),
        ]
    )
    best = json.loads((root / "run/best.json").read_text())
    w2c(
        [
            "predict",
            "--input",
            str(root / "prepared/synthetic/test/lq/test.png"),
            "--weights",
            str(root / "run" / best["checkpoint"]),
            "--marker",
            "synthetic",
            "--normalization",
            "prepared",
            "--device",
            args.device,
            "--output",
            str(root / "predictions"),
        ]
    )
    write_csv(
        root / "evaluation.csv",
        [
            dict(
                pair_id="test",
                marker="synthetic",
                field_id="field_2",
                group_id="synthetic_group_2",
                method="software_smoke_only",
                reference="prepared/synthetic/test/gt/test.png",
                prediction="predictions/enhanced.tif",
            )
        ],
    )
    w2c(["evaluate", "--manifest", str(root / "evaluation.csv"), "--output", str(root / "scores")])
    print("PASS: synthetic prepare/train/predict/evaluate workflow. Not scientific benchmark data.")


if __name__ == "__main__":
    main()
