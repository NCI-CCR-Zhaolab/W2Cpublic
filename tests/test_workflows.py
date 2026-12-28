import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from w2c.cli import main
from w2c.io import read_gray, write_u16
from w2c.model import RRDBNet


def test_help_without_weights():
    result = subprocess.run([sys.executable, "-m", "w2c", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "predict" in result.stdout


def test_entrypoint_import_has_no_cli_side_effect():
    result = subprocess.run(
        [sys.executable, "-c", "import w2c.__main__; print('import ok')"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "import ok"


def test_predict_cli_and_provenance(tmp_path):
    weights = tmp_path / "synthetic.pth"
    model = RRDBNet(num_feat=4, num_block=1, num_grow_ch=2)
    torch.save({"params_ema": model.state_dict(), "w2c_metadata": {"marker": "synthetic"}}, weights)
    image = tmp_path / "input.png"
    write_u16(image, np.ones((8, 9), np.float32) * 0.3)
    out = tmp_path / "predicted"
    args = [
        "predict",
        "--input",
        str(image),
        "--weights",
        str(weights),
        "--marker",
        "synthetic",
        "--output",
        str(out),
        "--normalization",
        "prepared",
        "--device",
        "cpu",
    ]
    assert main(args) == 0
    assert read_gray(out / "enhanced.tif").shape == (32, 36)
    info = json.loads((out / "provenance.json").read_text())
    assert info["checkpoint"]["marker_verified_from_checkpoint"]
    assert info["model_input_shape"] == [8, 9]
    with pytest.raises(SystemExit):
        main(args)


def test_evaluate_cli(tmp_path):
    image = tmp_path / "image.png"
    write_u16(image, np.random.default_rng(2).random((48, 48), dtype=np.float32))
    manifest = tmp_path / "evaluation.csv"
    manifest.write_text(
        "pair_id,marker,field_id,group_id,method,reference,prediction\n"
        "p1,dapi,f1,s1,identity,image.png,image.png\n"
    )
    with np.errstate(divide="ignore"):
        main(["evaluate", "--manifest", str(manifest), "--output", str(tmp_path / "scores")])
    with (tmp_path / "scores/per_field_metrics.csv").open() as f:
        row = list(csv.DictReader(f))[0]
    assert float(row["ssim"]) == 1.0
    assert float(row["foreground_nrmse_euclidean"]) == 0.0


def test_prepare_and_train_only_normalization(tmp_path):
    rows = []
    rng = np.random.default_rng(5)
    for i, split in enumerate(["train", "val", "test"]):
        image = rng.random((48, 48), dtype=np.float32) * (0.2 if split == "train" else 0.9)
        write_u16(tmp_path / (split + "_lr.png"), image[::4, ::4])
        write_u16(tmp_path / (split + "_hr.png"), image)
        rows.append(
            dict(
                pair_id=split,
                marker="dapi",
                field_id=f"f{i}",
                group_id=f"s{i}",
                split=split,
                lq=split + "_lr.png",
                gt=split + "_hr.png",
            )
        )
    path = tmp_path / "raw.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    main(
        [
            "prepare",
            "--manifest",
            str(path),
            "--registration",
            "none",
            "--output",
            str(tmp_path / "prepared"),
        ]
    )
    limits = json.loads((tmp_path / "prepared/normalization.json").read_text())
    assert limits["dapi"]["lq"]["high_value"] < 0.21 * 65535
    assert read_gray(tmp_path / "prepared/dapi/test/gt/test.png").shape == (48, 48)
