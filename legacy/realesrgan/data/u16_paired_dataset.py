"""Paired grayscale dataset that preserves 16-bit benchmark intensities.

The historical W2C loader called OpenCV with ``IMREAD_GRAYSCALE`` and then
divided by 255. OpenCV reduces 16-bit PNGs to uint8 under that flag. This
additive benchmark-only loader decodes with ``IMREAD_UNCHANGED`` and scales by
the actual integer dtype range before repeating grayscale into three channels.
"""

import os
import random

import cv2
import numpy as np
from basicsr.data.transforms import augment
from basicsr.utils import FileClient, img2tensor
from basicsr.utils.registry import DATASET_REGISTRY
from torch.utils import data as data
from torchvision.transforms.functional import normalize


def _decode_grayscale(content):
    encoded = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError("OpenCV could not decode image bytes")
    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image[:, :, 0]
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if np.issubdtype(image.dtype, np.floating):
        return image.astype(np.float32)
    raise TypeError(f"Unsupported image dtype: {image.dtype}")


@DATASET_REGISTRY.register()
class U16RealESRGANPairedDataset(data.Dataset):
    """BasicSR paired dataset with exact uint16-to-[0,1] decoding."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = dict(opt["io_backend"])
        self.gt_folder = opt["dataroot_gt"]
        self.lq_folder = opt["dataroot_lq"]
        self.mean = opt.get("mean")
        self.std = opt.get("std")
        with open(opt["meta_info"], encoding="utf-8") as stream:
            entries = [line.strip() for line in stream if line.strip()]
        self.paths = []
        for entry in entries:
            gt_rel, lq_rel = entry.split(", ")
            self.paths.append(
                {
                    "gt_path": os.path.join(self.gt_folder, gt_rel),
                    "lq_path": os.path.join(self.lq_folder, lq_rel),
                }
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if self.file_client is None:
            backend = self.io_backend_opt.pop("type")
            self.file_client = FileClient(backend, **self.io_backend_opt)
        paths = self.paths[index]
        img_gt = _decode_grayscale(self.file_client.get(paths["gt_path"], "gt"))
        img_lq = _decode_grayscale(self.file_client.get(paths["lq_path"], "lq"))
        scale = int(self.opt["scale"])
        if img_gt.shape != (img_lq.shape[0] * scale, img_lq.shape[1] * scale):
            raise ValueError(
                f"Scale mismatch for {paths['gt_path']}: GT={img_gt.shape}, "
                f"LQ={img_lq.shape}, scale={scale}"
            )

        if self.opt["phase"] == "train":
            gt_size = int(self.opt["gt_size"])
            if gt_size % scale:
                raise ValueError("gt_size must be divisible by scale")
            lq_size = gt_size // scale
            if img_lq.shape[0] < lq_size or img_lq.shape[1] < lq_size:
                raise ValueError(f"LQ image is smaller than crop: {img_lq.shape}, {lq_size}")
            top = random.randint(0, img_lq.shape[0] - lq_size)
            left = random.randint(0, img_lq.shape[1] - lq_size)
            img_lq = img_lq[top : top + lq_size, left : left + lq_size]
            img_gt = img_gt[
                top * scale : top * scale + gt_size,
                left * scale : left * scale + gt_size,
            ]
            # BasicSR's augmenter requires an explicit channel axis.
            img_gt = img_gt[:, :, None]
            img_lq = img_lq[:, :, None]
            img_gt, img_lq = augment(
                [img_gt, img_lq],
                self.opt.get("use_hflip", False),
                self.opt.get("use_rot", False),
            )

        if img_gt.ndim == 2:
            img_gt = img_gt[:, :, None]
        if img_lq.ndim == 2:
            img_lq = img_lq[:, :, None]
        img_gt = np.repeat(img_gt, 3, axis=2)
        img_lq = np.repeat(img_lq, 3, axis=2)
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=False, float32=True)

        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)
        return {
            "lq": img_lq,
            "gt": img_gt,
            "lq_path": paths["lq_path"],
            "gt_path": paths["gt_path"],
        }
