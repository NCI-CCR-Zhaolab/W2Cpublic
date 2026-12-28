import importlib.util
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def release_scanner():
    spec = importlib.util.spec_from_file_location(
        "release_scanner", ROOT / "scripts/check_release.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repository_release_scan():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_release.py")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["passed"]


def test_scanner_flags_weights_and_links(tmp_path):
    module = release_scanner()
    (tmp_path / "model.pth").write_bytes(b"not actually weights")
    (tmp_path / "link").symlink_to(tmp_path / "model.pth")
    result = module.check(tmp_path)
    assert not result["passed"]
    assert any(r["file"] == "model.pth" for r in result["failures"])
    assert any(r["reason"] == "symlink" for r in result["failures"])


@pytest.mark.parametrize("relative", sorted(release_scanner().APPROVED_FIGURES))
def test_scanner_checks_exact_approved_figure_bytes(tmp_path, relative):
    module = release_scanner()
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    original = (ROOT / relative).read_bytes()
    target.write_bytes(original)
    result = module.check(tmp_path)
    assert not any(r["file"] == relative for r in result["failures"])
    target.write_bytes(original + b"unreviewed change")
    result = module.check(tmp_path)
    assert any(
        r["file"] == relative and r["reason"] == "approved figure hash mismatch"
        for r in result["failures"]
    )


@pytest.mark.parametrize("relative", ["extra.png", "docs/assets/raw.png", "models/preview.png"])
def test_scanner_still_rejects_unapproved_images(tmp_path, relative):
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((ROOT / "docs/assets/fidelity-confocal.png").read_bytes())
    result = release_scanner().check(tmp_path)
    assert any(
        r["file"] == relative and r["reason"] == "data, weight, private artifact or secret file"
        for r in result["failures"]
    )


def test_documentation_figure_provenance_matches_release():
    manifest = json.loads((ROOT / "docs/assets/provenance.json").read_text())
    expected = release_scanner().APPROVED_FIGURES
    actual = {}
    for figure in manifest["panels"]:
        relative = "docs/assets/" + figure["file"]
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert digest == figure["export_sha256"]
        assert figure["pixel_identity_verified"] is True
        actual[relative] = digest
    assert actual == expected


@pytest.mark.parametrize("name", ["fidelity-details.png", "perceptual-details.png"])
def test_detail_tiles_retain_source_pixels(name):
    assets = ROOT / "docs/assets"
    manifest = json.loads((assets / "provenance.json").read_text())
    record = next(p for p in manifest["panels"] if p["file"] == name)
    with Image.open(assets / record["source_file"]) as image:
        source = image.convert("RGB")
    with Image.open(assets / name) as image:
        detail = image.convert("RGB")
    for tile in record["tiles"]:
        x, y, w, h = tile["crop_xywh"]
        dx, dy = tile["destination_xy"]
        assert source.crop((x, y, x + w, y + h)).tobytes() == detail.crop(
            (dx, dy, dx + w, dy + h)
        ).tobytes()


def test_gitignore_keeps_algorithm_sources(tmp_path):
    if not shutil.which("git"):
        pytest.skip("Git is needed to check upload exclusion rules")
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    included = [
        "legacy/realesrgan/data/u16_paired_dataset.py",
        "legacy/realesrgan/models/realesrgan_model.py",
        "models/README.md",
        *release_scanner().APPROVED_FIGURES,
    ]
    excluded = [
        "data/pairs.csv",
        "outputs/provenance.json",
        "models/dapi.pth",
        "docs/assets/raw.png",
    ]
    result = subprocess.run(
        ["git", "-C", str(tmp_path), "check-ignore", "--no-index", "--stdin"],
        input="\n".join(included + excluded) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(result.stdout.splitlines()) == set(excluded)


def test_complete_synthetic_workflow(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/smoke_test.py"), "--output", str(tmp_path / "demo")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS:" in result.stdout
    assert (tmp_path / "demo/scores/per_field_metrics.csv").is_file()
