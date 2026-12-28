import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from w2c.io import write_csv, write_u16
from w2c.model import RRDBNet


def test_framework_prepare_only_is_marker_specific(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "framework_launcher", root / "legacy/framework_train.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = []
    rng = np.random.default_rng(8)
    for i, split in enumerate(("train", "val", "test")):
        for marker in ("dapi", "cd3"):
            name = split + "_" + marker
            image = rng.random((16, 16), dtype=np.float32)
            write_u16(tmp_path / (name + "_lr.png"), image)
            write_u16(tmp_path / (name + "_hr.png"), np.repeat(np.repeat(image, 4, 0), 4, 1))
            rows.append(
                dict(
                    pair_id=name,
                    marker=marker,
                    field_id=f"f{i}",
                    group_id=f"g{i}",
                    split=split,
                    lq=name + "_lr.png",
                    gt=name + "_hr.png",
                )
            )
    manifest = tmp_path / "manifest.csv"
    write_csv(manifest, rows)
    weights = tmp_path / "synthetic.pth"
    torch.save(
        {"params_ema": RRDBNet(num_feat=4, num_block=1, num_grow_ch=2).state_dict()}, weights
    )
    args = Namespace(
        manifest=manifest,
        marker="dapi",
        recipe="fidelity",
        init=weights,
        init_discriminator=None,
        vgg=None,
        output=tmp_path / "framework",
        prepare_only=True,
    )
    result = module.build_options(args)
    options = yaml.safe_load((result / "resolved.yaml").read_text())
    assert options["datasets"]["train"]["type"] == "U16RealESRGANPairedDataset"
    assert "dapi" in (result / "train_pairs.txt").read_text()
    assert "cd3" not in (result / "train_pairs.txt").read_text()
    validation_paths = (result / "val_pairs.txt").read_text().strip().split(", ")
    assert all(Path(p).name.startswith("val_dapi_") for p in validation_paths)
    with pytest.raises(FileExistsError):
        module.build_options(args)
