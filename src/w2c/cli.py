"""Small command-line interface; no implicit downloads or output replacement."""

import argparse

from . import __version__


def parser():
    root = argparse.ArgumentParser(
        prog="w2c", description="Marker-specific 2D fluorescence enhancement"
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("predict", help="Enhance a single-channel 2D image with local weights")
    p.add_argument("--input", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--marker", required=True)
    p.add_argument("--recipe", choices=["fidelity", "perceptual"], default="fidelity",
                   help="Output-channel convention; must match the requested model recipe")
    p.add_argument("--sha256", help="Expected checkpoint hash supplied with the weights")
    p.add_argument("--output", required=True, help="New directory; must not already exist")
    p.add_argument("--device", default="cpu")
    p.add_argument("--normalization", choices=["prepared", "fixed"], required=True)
    p.add_argument("--low", type=float)
    p.add_argument("--high", type=float)
    p.add_argument(
        "--input-size",
        type=int,
        help="Explicit square input adapter; does not change physical field of view",
    )
    p.add_argument("--tile", type=int, default=0, help="LR tile width, 0=full-frame")
    p.add_argument(
        "--halo", type=int, default=32, help="LR context width per tile; not an exactness guarantee"
    )
    p = commands.add_parser("prepare", help="Prepare measured pairs using train-only normalization")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--registration", choices=["none", "translation"], required=True)
    p.add_argument(
        "--max-shift", type=float, default=30, help="Maximum accepted shift in native LR pixels"
    )
    p = commands.add_parser("train", help="Train one marker with the revised fidelity objective")
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--marker", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    init = p.add_mutually_exclusive_group(required=True)
    init.add_argument("--init", help="Local initialization checkpoint, not a URL")
    init.add_argument("--from-scratch", action="store_true")
    p = commands.add_parser(
        "evaluate", help="Score matching normalized prediction/reference images"
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--border", type=int, default=16)
    return root


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "predict":
            from .infer import run
        elif args.command == "prepare":
            from .prepare import run
        elif args.command == "train":
            from .train import run
        else:
            from .evaluate import run
        run(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    return 0
