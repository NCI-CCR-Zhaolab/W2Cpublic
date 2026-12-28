import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_repository_release_scan():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_release.py")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["passed"]


def test_scanner_flags_weights_and_links(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "release_scanner", ROOT / "scripts/check_release.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "model.pth").write_bytes(b"not actually weights")
    (tmp_path / "link").symlink_to(tmp_path / "model.pth")
    result = module.check(tmp_path)
    assert not result["passed"]
    assert any(r["file"] == "model.pth" for r in result["failures"])
    assert any(r["reason"] == "symlink" for r in result["failures"])


def test_gitignore_keeps_algorithm_sources(tmp_path):
    if not shutil.which("git"):
        pytest.skip("Git is needed to check upload exclusion rules")
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    paths = [
        "legacy/realesrgan/data/u16_paired_dataset.py",
        "legacy/realesrgan/models/realesrgan_model.py",
        "models/README.md",
        "data/pairs.csv",
        "outputs/provenance.json",
        "models/dapi.pth",
    ]
    result = subprocess.run(
        ["git", "-C", str(tmp_path), "check-ignore", "--no-index", "--stdin"],
        input="\n".join(paths) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(result.stdout.splitlines()) == set(paths[3:])


def test_complete_synthetic_workflow(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/smoke_test.py"), "--output", str(tmp_path / "demo")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS:" in result.stdout
    assert (tmp_path / "demo/scores/per_field_metrics.csv").is_file()
