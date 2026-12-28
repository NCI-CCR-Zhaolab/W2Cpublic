"""FP32 full-frame or context-padded tiled inference."""

import time
import warnings
import cv2
import numpy as np
import torch

from .checkpoint import load_checkpoint
from .io import environment, new_directory, normalize, read_gray, sha256, unit_image
from .io import write_json, write_u16


def device_from_string(value):
    try:
        device = torch.device(value)
    except RuntimeError as exc:
        raise ValueError("Use --device cpu or cuda[:index]") from exc
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are cpu and cuda[:index]")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu")
    if (
        device.type == "cuda"
        and device.index is not None
        and device.index >= torch.cuda.device_count()
    ):
        raise ValueError("CUDA device index is outside the available device range")
    return device


def reduce_bgr(output):
    return np.clip(output[0] * 0.114 + output[1] * 0.587 + output[2] * 0.299, 0, 1)


@torch.inference_mode()
def predict(model, image, device="cpu", tile=0, halo=32, recipe="fidelity"):
    image = unit_image(np.asarray(image))
    if image.ndim != 2 or tile < 0 or halo < 0:
        raise ValueError("Expected a 2D image and nonnegative tile/halo")
    if recipe not in {"fidelity", "perceptual"}:
        raise ValueError("Unknown inference recipe")
    model.eval()
    device = torch.device(device)
    h, w = image.shape

    def forward(patch):
        tensor = torch.from_numpy(np.ascontiguousarray(patch))[None, None].repeat(1, 3, 1, 1)
        result = model(tensor.to(device))[0].float().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Network produced non-finite output")
        if recipe == "perceptual":
            # Historical RealESRGANer: clamp RGB channels, then convert to gray.
            result = np.clip(result, 0, 1)
            return cv2.cvtColor(np.transpose(result, (1, 2, 0)), cv2.COLOR_RGB2GRAY)
        return reduce_bgr(result)

    if not tile or (tile >= h and tile >= w):
        return forward(image)
    warnings.warn(
        "Tiled inference is approximate; verify tile/halo sensitivity for quantitative use",
        UserWarning,
        stacklevel=2,
    )
    result = np.empty((4 * h, 4 * w), dtype=np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y1, x1 = min(y + tile, h), min(x + tile, w)
            py, px = max(0, y - halo), max(0, x - halo)
            qy, qx = min(h, y1 + halo), min(w, x1 + halo)
            restored = forward(image[py:qy, px:qx])
            result[4 * y : 4 * y1, 4 * x : 4 * x1] = restored[
                4 * (y - py) : 4 * (y1 - py), 4 * (x - px) : 4 * (x1 - px)
            ]
    return result


def run(args):
    if args.tile < 0 or args.halo < 0:
        raise ValueError("Tile and halo must be nonnegative")
    if args.input_size is not None and args.input_size < 1:
        raise ValueError("Input size must be positive")
    device = device_from_string(args.device)
    model, checkpoint = load_checkpoint(args.weights, device, args.sha256, args.marker)
    if not checkpoint["marker_verified_from_checkpoint"]:
        warnings.warn(
            "Legacy checkpoint has no marker label; confirm its identity with the provider"
        )
    raw = read_gray(args.input)
    if args.normalization == "prepared":
        if args.low is not None or args.high is not None:
            raise ValueError("Do not combine prepared mode with raw-intensity limits")
        image = unit_image(raw)
    else:
        if args.low is None or args.high is None:
            raise ValueError("fixed mode requires --low and --high from training normalization")
        image = raw.astype(np.float32)
    if args.input_size is not None:
        image = cv2.resize(image, (args.input_size, args.input_size), interpolation=cv2.INTER_AREA)
    if args.normalization == "fixed":
        # Match preparation: resample raw values first, normalize, quantize to uint16.
        image = np.round(normalize(image, args.low, args.high) * 65535).astype(np.float32) / 65535
    output = new_directory(args.output)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    recipe = getattr(args, "recipe", "fidelity")
    result = predict(model, image, device, args.tile, args.halo, recipe=recipe)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    write_u16(output / "enhanced.tif", result)
    write_json(
        output / "provenance.json",
        {
            "marker": args.marker,
            "recipe": recipe,
            "channel_reduction": "RGB channel clamp then grayscale" if recipe == "perceptual"
            else "BGR luminance then grayscale clamp",
            "checkpoint": checkpoint,
            "input_sha256": sha256(args.input),
            "input_shape": list(raw.shape),
            "model_input_shape": list(image.shape),
            "output_shape": list(result.shape),
            "normalization": args.normalization,
            "limits": [args.low, args.high],
            "input_adapter_size": args.input_size,
            "tile": args.tile,
            "halo": args.halo,
            "output_units": "normalized target-domain intensity encoded as uint16; not raw photon counts",
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "prediction_seconds": elapsed,
            "timing_scope": "single call including transfers/tiling, excluding model loading and file IO; not warmed-up kernel timing",
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            "environment": environment(),
        },
    )
    print(f"Saved {output / 'enhanced.tif'}")
