"""Image-quality definitions from the revised W2C paired-confocal evaluator.

Bright-pixel F1 is NOT cell-detection F1. Fourier consistency is NOT a direct
optical resolution measurement. Border and normalization must match methods.
"""

import math
import numpy as np
from scipy.stats import pearsonr
from skimage.filters import threshold_otsu
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def fourier_ring_consistency(reference: np.ndarray, prediction: np.ndarray, bins: int = 100):
    """Return prediction/target Fourier-ring consistency, not an FRC resolution claim."""
    height, width = reference.shape
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    first = np.fft.fftshift(np.fft.fft2((reference - reference.mean()) * window))
    second = np.fft.fftshift(np.fft.fft2((prediction - prediction.mean()) * window))
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    valid = radius <= 0.5
    ring = np.minimum((radius[valid] / 0.5 * bins).astype(np.int32), bins - 1)
    cross = first[valid] * np.conj(second[valid])
    numerator_real = np.bincount(ring, weights=cross.real, minlength=bins)
    numerator_imag = np.bincount(ring, weights=cross.imag, minlength=bins)
    power_first = np.bincount(ring, weights=np.abs(first[valid]) ** 2, minlength=bins)
    power_second = np.bincount(ring, weights=np.abs(second[valid]) ** 2, minlength=bins)
    frc = np.abs(numerator_real + 1j * numerator_imag) / np.sqrt(power_first * power_second + 1e-30)
    frequencies = (np.arange(bins) + 0.5) * 0.5 / bins
    auc = float(np.trapz(np.clip(frc, 0.0, 1.0), frequencies) / 0.5)
    below = frc < (1.0 / 7.0)
    cutoff = 0.5
    for index in range(4, bins - 2):
        if bool(np.all(below[index : index + 3])):
            cutoff = float(frequencies[index])
            break
    return auc, cutoff


def metrics(reference: np.ndarray, prediction: np.ndarray, border: int = 16) -> dict[str, float]:
    if reference.shape != prediction.shape or reference.ndim != 2:
        raise ValueError("Metrics require matching 2D images; no implicit registration or resize")
    if border < 0 or min(reference.shape) - 2 * border < 7:
        raise ValueError("Scored region must be at least 7 by 7 pixels")
    if any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 for a in (reference, prediction)):
        raise ValueError("Metrics require finite [0,1] images with fixed shared normalization")
    target = reference[border:-border, border:-border] if border else reference
    estimate = prediction[border:-border, border:-border] if border else prediction
    threshold = float(threshold_otsu(target)) if np.ptp(target) > 0 else 0.0
    threshold = max(threshold, 1.0 / 65535.0)
    foreground = target > threshold
    background = ~foreground
    predicted_foreground = estimate > threshold
    true_positive = int(np.count_nonzero(predicted_foreground & foreground))
    false_positive = int(np.count_nonzero(predicted_foreground & background))
    false_negative = int(np.count_nonzero((~predicted_foreground) & foreground))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    error = estimate - target
    target_norm = float(np.sqrt(np.sum(target**2)))
    fg_target_norm = float(np.sqrt(np.sum(target[foreground] ** 2))) if foreground.any() else 0.0
    pearson = (
        float(pearsonr(target.ravel(), estimate.ravel()).statistic)
        if np.ptp(target) and np.ptp(estimate)
        else math.nan
    )
    frc_auc, frc_cutoff = fourier_ring_consistency(target, estimate)
    return {
        "psnr_db": float(peak_signal_noise_ratio(target, estimate, data_range=1.0)),
        "ssim": float(structural_similarity(target, estimate, data_range=1.0)),
        "mae": float(np.mean(np.abs(error))),
        "nrmse_euclidean": float(np.sqrt(np.sum(error**2)) / max(target_norm, 1e-12)),
        "pearson_r": pearson,
        "foreground_threshold": threshold,
        "foreground_fraction": float(np.mean(foreground)),
        "foreground_mae": float(np.mean(np.abs(error[foreground])))
        if foreground.any()
        else math.nan,
        "foreground_nrmse_euclidean": (
            float(np.sqrt(np.sum(error[foreground] ** 2)) / max(fg_target_norm, 1e-12))
            if foreground.any()
            else math.nan
        ),
        "background_false_positive_fraction": (
            float(np.mean(estimate[background] > threshold)) if background.any() else math.nan
        ),
        "foreground_pixel_precision": float(precision),
        "foreground_pixel_recall": float(recall),
        "foreground_pixel_f1": float(2.0 * precision * recall / max(precision + recall, 1e-12)),
        "integrated_intensity_relative_error": float(
            (estimate.sum() - target.sum()) / max(float(target.sum()), 1e-12)
        ),
        "foreground_intensity_relative_error": (
            float(
                (estimate[foreground].sum() - target[foreground].sum())
                / max(float(target[foreground].sum()), 1e-12)
            )
            if foreground.any()
            else math.nan
        ),
        "fourier_ring_consistency_auc": frc_auc,
        "fourier_ring_consistency_cutoff_cycles_per_hr_pixel": frc_cutoff,
    }
