"""Portable marker-specific L1 training with EMA and validation-only selection.

This is a refactored trainer, not the original BasicSR training launcher.
The objective and selection metric follow the recorded revised recipe.
Sampling order and hardware can change the optimization trajectory.
"""

import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .data import PairedDataset, read_manifest
from .infer import device_from_string
from .io import environment, new_directory, sha256, write_csv, write_json
from .model import RRDBNet


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


@torch.inference_mode()
def validation_psnr(model, rows, device, border=16):
    values = []
    model.eval()
    for item in PairedDataset(rows):
        prediction = model(item["lq"][None].to(device))[0].cpu().numpy()
        reference = item["gt"].numpy()
        # Match BasicSR checkpoint selection: uint8-quantized three-channel PSNR.
        prediction = np.round(np.clip(prediction, 0, 1) * 255).astype(np.float64)
        reference = np.round(np.clip(reference, 0, 1) * 255).astype(np.float64)
        if border:
            prediction = prediction[:, border:-border, border:-border]
            reference = reference[:, border:-border, border:-border]
        if prediction.size == 0:
            raise ValueError("Validation image is too small for the border")
        mse = float(np.mean((prediction - reference) ** 2))
        values.append(10 * math.log10(255**2 / mse) if mse else math.inf)
    return float(np.mean(values))


def save_checkpoint(path, model, ema, optimizer, metadata):
    payload = {
        "params": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "params_ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "w2c_metadata": metadata,
    }
    with Path(path).open("xb") as handle:
        torch.save(payload, handle)


def validate_config(config):
    """Reject invalid settings before allocating a model or creating run files."""
    allowed = {
        "seed",
        "steps",
        "batch_size",
        "lr_patch_size",
        "learning_rate",
        "betas",
        "ema_decay",
        "lr_milestones",
        "lr_gamma",
        "validation_every",
        "crop_border",
        "workers",
        "network",
        "log_every",
    }
    if not isinstance(config, dict) or set(config) != allowed:
        raise ValueError(f"Configuration must contain exactly {sorted(allowed)}")
    for key in ("steps", "batch_size", "lr_patch_size", "validation_every", "log_every"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("workers", "crop_border", "seed"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if config["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    for key in ("ema_decay", "learning_rate", "lr_gamma"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if not 0 <= config["ema_decay"] < 1 or config["learning_rate"] <= 0 or config["lr_gamma"] <= 0:
        raise ValueError("Require 0 <= ema_decay < 1, learning_rate > 0 and lr_gamma > 0")
    betas = config["betas"]
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or any(type(b) not in (int, float) or not 0 <= b < 1 for b in betas)
    ):
        raise ValueError("betas must contain two numbers in [0,1)")
    milestones = config["lr_milestones"]
    if not isinstance(milestones, list) or any(type(m) is not int or m < 1 for m in milestones):
        raise ValueError("lr_milestones must be a list of positive integers")
    if milestones != sorted(set(milestones)):
        raise ValueError("lr_milestones must be increasing and contain no duplicates")
    network = config["network"]
    if not isinstance(network, dict) or set(network) != {"num_feat", "num_block", "num_grow_ch"}:
        raise ValueError("network must specify num_feat, num_block and num_grow_ch")
    if any(type(v) is not int or v < 1 for v in network.values()):
        raise ValueError("Network settings must be positive integers")


def run(args):
    with Path(args.config).open(encoding="utf-8") as handle:
        try:
            config = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML configuration: {exc}") from exc
    validate_config(config)
    rows = read_manifest(args.manifest)
    train_rows = [r for r in rows if r["marker"] == args.marker and r["split"] == "train"]
    val_rows = [r for r in rows if r["marker"] == args.marker and r["split"] == "val"]
    if len(train_rows) < config["batch_size"] or not val_rows:
        raise ValueError("Need at least one full training batch and nonempty validation data")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device_from_string(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.init:
        model, initialization = load_checkpoint(args.init, device, expected_marker=args.marker)
        if model.config != config["network"]:
            raise ValueError("Initialization architecture does not match training configuration")
    elif args.from_scratch:
        model, initialization = RRDBNet(**config["network"]).to(device), {"from_scratch": True}
    else:
        raise ValueError("Supply --init or explicitly choose --from-scratch")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"], betas=tuple(config["betas"]), weight_decay=0
    )
    dataset = PairedDataset(train_rows, config["lr_patch_size"], augment=True)
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=config["workers"],
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
    )
    out = new_directory(args.output)
    write_json(out / "configuration.json", config)
    write_json(
        out / "provenance.json",
        {
            "marker": args.marker,
            "initialization": initialization,
            "environment": environment(),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "manifest_sha256": sha256(args.manifest),
            "training_pairs": len(train_rows),
            "validation_pairs": len(val_rows),
            "test_images_used_for_training_or_selection": False,
            "implementation": "portable fidelity trainer; not bitwise retraining of BasicSR runs",
        },
    )
    iterator = iter(loader)
    best_score, best_step = -math.inf, None
    history = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for step in range(1, config["steps"] + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        # BasicSR updates its scheduler before optimizing each iteration.
        lr = config["learning_rate"] * config["lr_gamma"] ** sum(
            step > m for m in config["lr_milestones"]
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch["lq"].to(device))
        loss = torch.nn.functional.l1_loss(prediction, batch["gt"].to(device))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for averaged, current in zip(ema.parameters(), model.parameters()):
                averaged.mul_(config["ema_decay"]).add_(current, alpha=1 - config["ema_decay"])
        if step % config["log_every"] == 0 or step == 1:
            print(f"step={step} l1={float(loss):.7g} lr={lr:.7g}", flush=True)
        if step % config["validation_every"] == 0 or step == config["steps"]:
            score = validation_psnr(ema, val_rows, device, config["crop_border"])
            if math.isnan(score):
                raise RuntimeError("Validation returned NaN")
            if score > best_score:
                best_score, best_step = score, step
            record = {
                "step": step,
                "train_l1": float(loss),
                "validation_psnr_rgb_u8": score,
                "elapsed_seconds_including_validation": time.perf_counter() - started,
            }
            history.append(record)
            save_checkpoint(
                out / f"step_{step:06d}.pth",
                model,
                ema,
                optimizer,
                {
                    "marker": args.marker,
                    "step": step,
                    "scale": 4,
                    "normalization": "prepared image / dtype range; request training-domain limits separately",
                },
            )
            print(f"validation step={step} psnr={score:.5f} best_step={best_step}", flush=True)
    write_csv(out / "training_history.csv", history)
    write_json(
        out / "best.json",
        {
            "checkpoint": f"step_{best_step:06d}.pth",
            "step": best_step,
            "validation_psnr_rgb_u8": best_score if math.isfinite(best_score) else "inf",
            "selection": "maximum mean validation PSNR; earliest tie",
        },
    )
    print(f"Completed. Selected checkpoint is recorded in {out / 'best.json'}")
