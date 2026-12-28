"""Restricted checkpoint loading; never download or silently substitute weights."""

from pathlib import Path
import pickle

import torch

from .io import sha256
from .model import RRDBNet


def load_checkpoint(path, device="cpu", expected_sha256=None, expected_marker=None):
    path = Path(path)
    actual_hash = sha256(path)
    if expected_sha256 is not None and actual_hash.lower() != expected_sha256.lower():
        raise ValueError("Checkpoint SHA-256 does not match")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise ValueError(
            "Cannot load this checkpoint safely. Request a plain RRDB state dictionary or "
            "params/params_ema checkpoint from the provider; do not disable restricted loading."
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("Expected a state dictionary or params_ema/params checkpoint")
    metadata = payload.get("w2c_metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Invalid checkpoint metadata")
    marker = metadata.get("marker")
    if marker and expected_marker and marker != expected_marker:
        raise ValueError(f"Checkpoint marker {marker!r} does not match {expected_marker!r}")
    key = "params_ema" if "params_ema" in payload else "params" if "params" in payload else None
    state = payload[key] if key else payload
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError(
            "Unsupported checkpoint; only plain tensor state dictionaries are accepted"
        )
    # Infer widths from weights, never from executable classes in a checkpoint.
    try:
        blocks = {int(k.split(".")[1]) for k in state if k.startswith("body.")}
        config = {
            "num_feat": state["conv_first.weight"].shape[0],
            "num_block": max(blocks) + 1,
            "num_grow_ch": state["body.0.rdb1.conv1.weight"].shape[0],
        }
        if state["conv_first.weight"].shape[1] != 3:
            raise ValueError("Only 4x, 3-input-channel checkpoints are supported")
        model = RRDBNet(**config)
        model.load_state_dict(state, strict=True)
    except (KeyError, RuntimeError, IndexError, ValueError) as exc:
        raise ValueError("Weights do not match the supported 4x RRDB architecture") from exc
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Checkpoint contains non-finite weights")
    model.eval().to(device)
    return model, {
        "sha256": actual_hash,
        "parameter_key": key or "bare_state_dict",
        "architecture": config,
        "metadata": metadata,
        "marker_verified_from_checkpoint": bool(marker and expected_marker),
    }
