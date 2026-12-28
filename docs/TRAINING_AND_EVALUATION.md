# Training and evaluation

This page describes **W2C-Fidelity**. The separate two-stage **W2C-Perceptual**
configuration is documented in [PERCEPTUAL.md](PERCEPTUAL.md).

## Revised primary recipe

| Setting | Value |
|---|---|
| Generator | Published 4x RRDBNet; 23 blocks, 64 features, growth width 32 |
| Parameters | 16,697,987 |
| Training unit | One marker per model |
| Input/reference patches | 64x64 / 256x256 |
| Objective | Mean absolute intensity error (L1) |
| Target sharpening / adversarial / perceptual losses | None |
| High-order synthetic degradation | None; use measured prepared pairs |
| Optimizer | Adam; initial learning rate 0.0002, betas 0.9/0.99, no weight decay |
| Schedule | 25,000 updates; learning rate halved after 20,000 completed updates |
| Batch | 9 |
| EMA | 0.999 decay; used for validation and inference |
| Augmentation | Paired horizontal/vertical flips and transpose |
| Validation | Every 1,000 updates, separate from test |
| Checkpoint choice | Highest mean validation PSNR; earliest tie |
| Initialization | Official upstream ESRGAN generator, provided separately |

The original primary runs used seed 20260917; two recorded repeat seeds were
20260919 and 20260920. Primary validation-selected steps were DAPI 4000, CD3 3000,
CD45 2000 and panCK 3000. These are identifiers for the existing models, **not**
fixed stopping rules for new datasets. Training from scratch is a different
experiment. ESRGAN initialization is not the same as evaluating an unmodified
RealESRGAN_x4plus model.

The portable trainer uses the same network operations and L1/EMA recipe, but has
a new training loop, shuffled data loading, and updated dependencies. It is not
bitwise equivalent to the original BasicSR run. Exact historical source components
and a framework-based route are retained under `legacy/`. No new full-length
scientific training was performed to validate this software release.

The Fidelity trainer intentionally does not expose GAN, perceptual, synthetic-noise,
or target-sharpening switches. This prevents accidental mixing of experimental
recipes. It saves a distinct checkpoint per validation event, plus the actual
configuration, initialization hash, data-manifest hash, versions, hardware and
training history. Interrupted outputs are not silently overwritten or resumed.

## Data separation

The manifest is the authority for splits. Paths are relative to the manifest.
`pair_id` identifies a marker-image pair; `field_id` identifies the shared field
across channels; `group_id` should identify the specimen or other justified
independent acquisition group. All three partitions must be chosen without using
test performance. Use globally unique field/group identifiers across acquisitions.

The software checks field/group disjointness and repeated paths. Preparation also
checks byte-identical images across partitions. These checks cannot detect every
duplicate crop, establish specimen identity, or repair incorrect labels. Inspect
related fields, serial sections and repeated acquisitions using imaging records.
The software does not fabricate specimen IDs or automatically assign crops to splits.

The existing revised paired-confocal collection contains 303 pairs: 180 training,
61 validation and 62 test. DAPI/CD3 share fields. The documented field grouping
does not establish specimen-independent testing. Those data are not distributed
in this repository, and the three-row example manifest is only a format example.

## Validation is not the reported test metric

To match the recorded BasicSR checkpoint-selection rule, validation PSNR uses
clipped, **uint8-quantized three-channel** predictions and references with a
16-high-resolution-pixel border excluded. It is not the final grayscale test score.

Final image-quality evaluation uses fixed BGR-luminance grayscale predictions,
float32 intensities normalized to [0,1], and a 16-pixel border by default.
Scoring saved uint16 predictions introduces a small quantization difference from
the original evaluator, which scored in-memory float predictions before saving.
The `metrics()` Python API accepts those float predictions directly when exact
pre-save evaluation is required.

## Metric definitions

- PSNR: 10 log10(1/MSE), on the full scored field; higher is better.
- SSIM: scikit-image structural similarity, 7x7 uniform windows, sample covariance,
  data range 1; higher is better. This is the paired-confocal convention, not the
  different Gaussian-window convention used in some widefield sensitivity analyses.
- NRMSE: Euclidean error norm divided by reference norm; lower is better.
- Foreground: a single Otsu threshold from the scored reference, floored at 1/65535.
  This same reference-derived mask is used for every compared method.
- Bright-pixel precision, recall and F1: thresholded intensity agreement; not cell
  identification, segmentation, or instance matching.
- Background false-positive fraction: fraction of reference-background pixels
  predicted above the reference threshold; lower is better.
- Frequency-consistency AUC: normalized area of prediction/reference Fourier-ring
  agreement. It is not an independently measured FRC resolution value.

PSNR/SSIM include background; foreground-only metrics do not. An empty foreground
gives NaN for foreground intensity-error metrics. Bright-pixel precision, recall
and F1 use zero for an empty denominator, matching the recorded evaluator; those
zeros do not measure restoration quality on a blank field. Do not call all scores
"foreground-only" or silently discard blank fields after inspecting method results.
An exact image match gives infinite PSNR, not an arbitrary capped number.

The evaluator requires each method to have the same set of fields and references.
It exports one row per method-field, without computing population p-values.
Statistical inference must use genuinely independent specimens or justified groups,
paired comparisons, and a declared multiple-comparison strategy. Pixels and training
seeds are not independent biological replicates. Additional cell segmentation and
manual-mask scoring require a separately specified, fixed segmentation pipeline.

## Runtime

Inference provenance measures one prediction call, including transfer, reduction,
and tiling, but excluding checkpoint loading and image-file I/O. It is not a warmed-up
GPU-kernel benchmark. Training elapsed time includes validation/checkpoint work.
Compare methods on the same hardware, grid size, batch size, precision, and timing
scope. The release does not substitute older runtime measurements for a newly
measured result.
