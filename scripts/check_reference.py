"""Read-only checkpoint regression against BasicSR in a reference environment.

No weights, input images or predictions are copied into this repository.
Use a trusted local BasicSR installation and optional original evaluator file.
"""

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from w2c.checkpoint import load_checkpoint
from w2c.infer import predict
from w2c.io import read_gray, sha256, unit_image
from w2c.metrics import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--image",
        type=Path,
        help="Optional prepared uint16 image; only a small crop is read into inference",
    )
    parser.add_argument("--original-metrics", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    import torchvision.transforms.functional as functional

    # BasicSR 1.4.2 imports a module removed in recent TorchVision releases.
    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    from basicsr.archs.rrdbnet_arch import RRDBNet

    candidate, info = load_checkpoint(args.weights)
    reference = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, **candidate.config).eval()
    reference.load_state_dict(candidate.state_dict(), strict=True)
    image = (
        unit_image(read_gray(args.image))[:24, :28]
        if args.image
        else np.random.default_rng(4).random((24, 28), dtype=np.float32)
    )
    x = torch.from_numpy(image.copy())[None, None].repeat(1, 3, 1, 1)
    with torch.inference_mode():
        expected = reference(x)[0].numpy()
    expected_gray = np.clip(0.114 * expected[0] + 0.587 * expected[1] + 0.299 * expected[2], 0, 1)
    actual = predict(candidate, image)
    np.testing.assert_allclose(actual, expected_gray, rtol=1e-6, atol=1e-6)
    report = {
        "checkpoint_sha256": info["sha256"],
        "input_shape": list(image.shape),
        "max_abs_error": float(np.max(np.abs(actual - expected_gray))),
        "output_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
        "torch_version": str(torch.__version__),
        "checkpoint_compatibility_passed": True,
    }
    if args.original_metrics:
        # Execute only the two inspected metric functions, not the source file's main program.
        import math
        from scipy.stats import pearsonr
        from skimage.filters import threshold_otsu
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity

        tree = ast.parse(args.original_metrics.read_text())
        nodes = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in {"metrics", "fourier_ring_consistency"}
        ]
        if len(nodes) != 2:
            raise ValueError("Expected the two original metric functions")
        scope = dict(
            np=np,
            math=math,
            pearsonr=pearsonr,
            threshold_otsu=threshold_otsu,
            peak_signal_noise_ratio=peak_signal_noise_ratio,
            structural_similarity=structural_similarity,
            BORDER=16,
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "original_metrics", "exec"), scope)
        rng = np.random.default_rng(1)
        target = rng.random((96, 112), dtype=np.float32)
        old, new = scope["metrics"](target, actual), metrics(target, actual)
        for key in old:
            np.testing.assert_allclose(new[key], old[key], rtol=1e-7, atol=1e-7, equal_nan=True)
        report["metric_parity_passed"] = True
        report["metric_count"] = len(old)
        report["original_metric_source_sha256"] = sha256(args.original_metrics)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
