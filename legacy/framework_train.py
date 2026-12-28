"""Explicit, create-only launcher for the retained framework training recipes.

Only locally supplied weights are allowed. No auto-resume or arbitrary BasicSR
command overrides are exposed. This optional route requires a CUDA GPU.
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

from w2c.data import PairedDataset, read_manifest
from w2c.io import new_directory, sha256, write_json


def build_options(args):
    rows = read_manifest(args.manifest)
    subsets = {
        split: [r for r in rows if r["marker"] == args.marker and r["split"] == split]
        for split in ("train", "val")
    }
    for subset in subsets.values():
        data = PairedDataset(subset)
        for i in range(len(data)):
            data[i]  # Check every training/validation pair before starting; no test pixels read.
    for key in ("init", "init_discriminator", "vgg"):
        value = getattr(args, key)
        if value and not Path(value).is_file():
            raise FileNotFoundError(value)
    if args.recipe == "gan" and (not args.init_discriminator or not args.vgg):
        raise ValueError("GAN training requires local --init-discriminator and --vgg weights")
    source = Path(__file__).parent / "configs" / (args.recipe + ".yaml")
    options = yaml.safe_load(source.read_text())
    out = new_directory(args.output).resolve()
    options["name"] = "w2c_" + args.marker + "_" + args.recipe
    options["path"]["pretrain_network_g"] = str(Path(args.init).resolve())
    if args.recipe == "gan":
        options["path"]["pretrain_network_d"] = str(Path(args.init_discriminator).resolve())
    for split, subset in subsets.items():
        meta = out / (split + "_pairs.txt")
        if any(", " in r[k] or "\n" in r[k] for r in subset for k in ("gt", "lq")):
            raise ValueError("Legacy meta format cannot encode commas/newlines in paths")
        with meta.open("x") as handle:
            handle.write("\n".join(r["gt"] + ", " + r["lq"] for r in subset) + "\n")
        options["datasets"][split].update(
            name="w2c_" + split, dataroot_gt="", dataroot_lq="", meta_info=str(meta)
        )
    with (out / "resolved.yaml").open("x") as handle:
        yaml.safe_dump(options, handle, sort_keys=False)
    write_json(
        out / "input_provenance.json",
        {
            "marker": args.marker,
            "recipe": args.recipe,
            "manifest_sha256": sha256(args.manifest),
            "initialization_sha256": sha256(args.init),
            "discriminator_sha256": sha256(args.init_discriminator)
            if args.init_discriminator
            else None,
            "vgg_sha256": sha256(args.vgg) if args.vgg else None,
            "test_pixels_read": False,
            "prepare_only": args.prepare_only,
        },
    )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--recipe", choices=["fidelity", "gan"], required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--init-discriminator")
    parser.add_argument("--vgg")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate inputs and generate options without starting training",
    )
    args = parser.parse_args(argv)
    if not args.prepare_only:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Retained Real-ESRGAN framework training requires CUDA")
        if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 6):
            raise RuntimeError("Use PyTorch >=2.6 for restricted default checkpoint loading")
    # Capture VGG path before changing working directory.
    vgg = str(Path(args.vgg).resolve()) if args.vgg else None
    out = build_options(args)
    if args.prepare_only:
        print(f"Prepared options at {out / 'resolved.yaml'}; no training started")
        return
    import torch
    import torchvision.transforms.functional as functional

    # BasicSR 1.4.2 imports a removed TorchVision module for rgb_to_grayscale.
    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    import basicsr.archs.vgg_arch as vgg_arch
    import basicsr.utils.download_util as download_util
    from basicsr.train import train_pipeline
    import realesrgan.archs  # noqa: F401
    import realesrgan.data  # noqa: F401
    import realesrgan.models  # noqa: F401

    def refuse_download(*a, **kw):
        raise RuntimeError("Automatic weight downloads are disabled; supply local weights")

    torch.hub.download_url_to_file = refuse_download
    download_util.download_url_to_file = refuse_download
    if vgg:
        vgg_arch.VGG_PRETRAIN_PATH = vgg
    original_cwd, original_argv = Path.cwd(), sys.argv[:]
    try:
        os.chdir(out)
        sys.argv = [__file__, "-opt", str(out / "resolved.yaml"), "--launcher", "none"]
        train_pipeline(str(out))
    finally:
        os.chdir(original_cwd)
        sys.argv = original_argv


if __name__ == "__main__":
    main()
