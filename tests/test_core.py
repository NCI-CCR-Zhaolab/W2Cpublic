import argparse
import csv
import json

import numpy as np
import pytest
import torch

from w2c.checkpoint import load_checkpoint
from w2c.data import PairedDataset, read_manifest
from w2c.infer import predict, reduce_bgr
from w2c.io import new_directory, normalize, read_gray, unit_image, write_u16
from w2c.metrics import metrics
from w2c.model import RRDBNet
from w2c.prepare import adapt_lq, estimate_shift
from w2c.train import run as train, validation_psnr


def tiny():
    return RRDBNet(num_feat=4, num_block=1, num_grow_ch=2)


def test_published_parameter_count():
    assert sum(p.numel() for p in RRDBNet().parameters()) == 16697987


def test_model_scale_and_strict_input():
    model = tiny()
    assert model(torch.zeros(1, 3, 5, 7)).shape == (1, 3, 20, 28)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, 5, 7))


def test_uint16_precision_and_no_overwrite(tmp_path):
    values = np.array([[1, 256, 257], [512, 65534, 65535]], dtype=np.uint16)
    for suffix in ("png", "tif"):
        path = tmp_path / ("image." + suffix)
        write_u16(path, values.astype(np.float32) / 65535)
        np.testing.assert_array_equal(read_gray(path), values)
        with pytest.raises(FileExistsError):
            write_u16(path, values.astype(np.float32) / 65535)
    assert unit_image(values)[0, 0] > 0
    assert unit_image(values)[0, 1] != unit_image(values)[0, 2]


def test_reject_color_stack_and_nonfinite(tmp_path):
    import tifffile

    for name, array in [
        ("stack", np.zeros((3, 8, 8), np.uint16)),
        ("nan", np.full((8, 8), np.nan, np.float32)),
    ]:
        path = tmp_path / (name + ".tif")
        tifffile.imwrite(path, array, photometric="minisblack")
        with pytest.raises(ValueError):
            read_gray(path)
    with pytest.raises(ValueError):
        unit_image(np.array([[2.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        normalize(np.ones((2, 2)), 1, 1)


def test_output_directory_protection(tmp_path):
    with pytest.raises(FileExistsError):
        new_directory(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        new_directory(link)


def test_bgr_reduction():
    output = np.array([[[1.0]], [[0.5]], [[0.0]]], dtype=np.float32)
    assert reduce_bgr(output)[0, 0] == pytest.approx(0.4075)


def test_checkpoint_ema_precedence_and_hash(tmp_path):
    model = tiny()
    path = tmp_path / "local.pth"
    torch.save(
        {"params_ema": model.state_dict(), "params": {}, "w2c_metadata": {"marker": "dapi"}}, path
    )
    loaded, info = load_checkpoint(path, expected_marker="dapi")
    assert info["parameter_key"] == "params_ema"
    assert info["marker_verified_from_checkpoint"]
    x = torch.rand(1, 3, 6, 7)
    torch.testing.assert_close(model(x), loaded(x), rtol=0, atol=0)
    with pytest.raises(ValueError, match="SHA"):
        load_checkpoint(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="marker"):
        load_checkpoint(path, expected_marker="cd45")


@pytest.mark.parametrize("key", ["params", None])
def test_checkpoint_other_supported_formats(tmp_path, key):
    state = tiny().state_dict()
    path = tmp_path / "weights.pth"
    torch.save({key: state} if key else state, path)
    assert load_checkpoint(path)[0].config["num_block"] == 1


def test_checkpoint_strict_keys(tmp_path):
    state = tiny().state_dict()
    del state["conv_last.bias"]
    path = tmp_path / "weights.pth"
    torch.save(state, path)
    with pytest.raises(ValueError, match="architecture"):
        load_checkpoint(path)


def test_tiles_with_full_context_match():
    model = tiny()
    image = np.random.default_rng(2).random((9, 11), dtype=np.float32)
    full = predict(model, image)
    with pytest.warns(UserWarning, match="approximate"):
        tiled = predict(model, image, tile=4, halo=20)
    np.testing.assert_allclose(full, tiled, rtol=0, atol=0)
    assert tiled.shape == (36, 44)


def test_metric_identity_and_shape():
    x = np.random.default_rng(1).random((40, 48), dtype=np.float32)
    with np.errstate(divide="ignore"):
        score = metrics(x, x)
    assert np.isinf(score["psnr_db"])
    assert score["ssim"] == pytest.approx(1)
    assert score["foreground_nrmse_euclidean"] == 0
    assert score["foreground_pixel_f1"] == 1
    with pytest.raises(ValueError, match="matching"):
        metrics(x, x[:, :30])
    with pytest.raises(ValueError, match="7 by 7"):
        metrics(x, x, border=20)
    assert metrics(x, x * 0.9, border=0)["mae"] > 0


def test_blank_metrics_are_explicit():
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = metrics(np.zeros((40, 40), np.float32), np.zeros((40, 40), np.float32))
    assert np.isnan(scores["foreground_nrmse_euclidean"])
    assert np.isnan(scores["pearson_r"])


def create_pairs(tmp_path, cross_group=False):
    rows = []
    rng = np.random.default_rng(1)
    for i, split in enumerate(["train", "val", "test"]):
        low = rng.random((12, 12), dtype=np.float32)
        high = np.repeat(np.repeat(low, 4, axis=0), 4, axis=1)
        write_u16(tmp_path / f"{split}_low.png", low)
        write_u16(tmp_path / f"{split}_high.png", high)
        rows.append(
            dict(
                pair_id=split,
                marker="dapi",
                field_id=f"field{i}",
                group_id="same" if cross_group else f"group{i}",
                split=split,
                lq=f"{split}_low.png",
                gt=f"{split}_high.png",
            )
        )
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_group_leakage_rejected(tmp_path):
    path = create_pairs(tmp_path, cross_group=True)
    with pytest.raises(ValueError, match="group"):
        read_manifest(path)


def test_paired_crops_stay_aligned(tmp_path):
    rows = read_manifest(create_pairs(tmp_path))
    sample = PairedDataset(rows[:1], crop_size=8, augment=True)[0]
    assert sample["lq"].shape == (3, 8, 8)
    assert sample["gt"].shape == (3, 32, 32)
    torch.testing.assert_close(sample["gt"][:, ::4, ::4], sample["lq"], rtol=0, atol=0)


def test_one_marker_enforced(tmp_path):
    rows = read_manifest(create_pairs(tmp_path))
    rows[1]["marker"] = "cd3"
    with pytest.raises(ValueError, match="one marker"):
        PairedDataset(rows)


def test_translation_direction():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(1)
    high = gaussian_filter(rng.random((64, 64)), 1).astype(np.float32)
    low = np.roll(high, 3, axis=0)
    delta = estimate_shift(low, high)
    assert delta[0] == pytest.approx(3, abs=0.3)
    corrected = adapt_lq(low, high.shape, delta)
    assert np.mean((corrected[8:-8] - high[8:-8]) ** 2) < np.mean((low[8:-8] - high[8:-8]) ** 2)


def test_training_smoke(tmp_path):
    import yaml

    manifest = create_pairs(tmp_path)
    config = dict(
        seed=3,
        steps=2,
        batch_size=1,
        lr_patch_size=8,
        learning_rate=0.0002,
        betas=[0.9, 0.99],
        ema_decay=0.999,
        lr_milestones=[2],
        lr_gamma=0.5,
        validation_every=1,
        crop_border=4,
        workers=0,
        log_every=1,
        network=dict(num_feat=4, num_block=1, num_grow_ch=2),
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    args = argparse.Namespace(
        config=cfg,
        manifest=manifest,
        marker="dapi",
        device="cpu",
        init=None,
        from_scratch=True,
        output=tmp_path / "run",
    )
    train(args)
    best = json.loads((args.output / "best.json").read_text())
    model, _ = load_checkpoint(args.output / best["checkpoint"], expected_marker="dapi")
    assert np.isfinite(validation_psnr(model, read_manifest(manifest)[1:2], "cpu", 4))
    assert len(list(args.output.glob("step_*.pth"))) == 2
    with pytest.raises(FileExistsError):
        train(args)
