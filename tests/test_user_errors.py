"""Invalid input must fail clearly without creating a misleading result folder."""

import copy
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from w2c.checkpoint import load_checkpoint
from w2c.cli import main
from w2c.data import read_manifest
from w2c.evaluate import run as evaluate
from w2c.infer import device_from_string
from w2c.io import read_gray, write_csv, write_u16
from w2c.train import validate_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "key,value",
    [
        ("steps", True),
        ("workers", 1.5),
        ("seed", -1),
        ("seed", 2**32),
        ("crop_border", "16"),
        ("learning_rate", float("nan")),
        ("learning_rate", float("inf")),
        ("ema_decay", 1.0),
        ("lr_gamma", -0.5),
        ("betas", [0.9]),
        ("betas", [0.9, float("nan")]),
        ("lr_milestones", [20000, 20000]),
        ("lr_milestones", [4, 2]),
        ("lr_milestones", "20000"),
        ("network", {"num_feat": 4}),
    ],
)
def test_invalid_training_settings(key, value):
    config = yaml.safe_load((ROOT / "configs/fidelity_x4.yaml").read_text())
    validate_config(config)
    invalid = copy.deepcopy(config)
    invalid[key] = value
    with pytest.raises(ValueError):
        validate_config(invalid)


def test_incomplete_evaluation_csv_has_clear_error(tmp_path, capsys):
    manifest = tmp_path / "scores.csv"
    manifest.write_text(
        "pair_id,marker,field_id,group_id,method,reference,prediction\np1,dapi,f1,g1,W2C,ref.png\n"
    )
    output = tmp_path / "results"
    with pytest.raises(SystemExit) as caught:
        main(["evaluate", "--manifest", str(manifest), "--output", str(output)])
    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "must be nonempty" in error and "Traceback" not in error
    assert not output.exists()


def test_evaluation_requires_matched_method_fields(tmp_path):
    rows = [
        dict(
            pair_id=p,
            marker="dapi",
            field_id=p,
            group_id="g1",
            method=m,
            reference="absent.png",
            prediction="also_absent.png",
        )
        for p, m in [("p1", "W2C"), ("p2", "baseline")]
    ]
    manifest = tmp_path / "evaluation.csv"
    write_csv(manifest, rows)
    with pytest.raises(ValueError, match="different evaluated pair sets"):
        evaluate(Namespace(manifest=manifest, output=tmp_path / "scores", border=0))
    assert not (tmp_path / "scores").exists()


@pytest.mark.parametrize("mismatch", ["reference", "marker", "duplicate"])
def test_evaluation_rejects_changed_reference_or_identifiers(tmp_path, mismatch):
    rng = np.random.default_rng(2)
    for filename in ("reference.png", "different.png"):
        write_u16(tmp_path / filename, rng.random((16, 16), dtype=np.float32))
    first = dict(
        pair_id="p1",
        marker="dapi",
        field_id="f1",
        group_id="g1",
        method="W2C",
        reference="reference.png",
        prediction="different.png",
    )
    second = first | {"method": "baseline"}
    if mismatch == "reference":
        second["reference"] = "different.png"
    elif mismatch == "marker":
        second["marker"] = "cd3"
    else:
        second["method"] = "W2C"
    manifest = tmp_path / "evaluation.csv"
    write_csv(manifest, [first, second])
    with pytest.raises(ValueError, match="same reference|Duplicate"):
        evaluate(Namespace(manifest=manifest, output=tmp_path / "scores", border=0))
    assert not (tmp_path / "scores").exists()


def test_checkpoint_restricted_loading_is_not_disabled(tmp_path):
    checkpoint = tmp_path / "unsupported.pth"
    torch.save({"unrecognized_python_object": Path("example")}, checkpoint)
    with pytest.raises(ValueError, match="do not disable restricted loading"):
        load_checkpoint(checkpoint)


@pytest.mark.parametrize(
    "option,value", [("--tile", "-1"), ("--halo", "-1"), ("--input-size", "0")]
)
def test_invalid_prediction_settings_before_weight_load(tmp_path, option, value, capsys):
    output = tmp_path / "prediction"
    with pytest.raises(SystemExit):
        main(
            [
                "predict",
                "--input",
                "unused.png",
                "--weights",
                "unused.pth",
                "--marker",
                "dapi",
                "--normalization",
                "prepared",
                "--output",
                str(output),
                option,
                value,
            ]
        )
    assert not output.exists()
    assert "Traceback" not in capsys.readouterr().err


def test_missing_image_and_invalid_device_are_actionable(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="Image file not found"):
        read_gray(tmp_path / "absent.png")
    with pytest.raises(ValueError, match="device"):
        device_from_string("not-a-device")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA requested but unavailable"):
        device_from_string("cuda")


def test_spreadsheet_utf8_bom_is_accepted(tmp_path):
    image = np.random.default_rng(2).random((16, 16), dtype=np.float32)
    write_u16(tmp_path / "low.png", image)
    write_u16(tmp_path / "high.png", np.repeat(np.repeat(image, 4, 0), 4, 1))
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        "pair_id,marker,field_id,group_id,split,lq,gt\np1,dapi,f1,g1,train,low.png,high.png\n",
        encoding="utf-8-sig",
    )
    assert read_manifest(manifest)[0]["pair_id"] == "p1"
    evaluation = tmp_path / "scores.csv"
    evaluation.write_text(
        "pair_id,marker,field_id,group_id,method,reference,prediction\n"
        " p1 ,dapi,f1,g1, W2C , high.png ,high.png\n",
        encoding="utf-8-sig",
    )
    with np.errstate(divide="ignore"):
        evaluate(Namespace(manifest=evaluation, output=tmp_path / "scores", border=0))
    assert (tmp_path / "scores/per_field_metrics.csv").is_file()
