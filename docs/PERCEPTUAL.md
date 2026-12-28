# W2C-Perceptual

This is the authors' two-stage configuration, not the direct-pair GAN benchmark
in `legacy/configs/gan.yaml`. Both W2C recipes use the same 23-block, 4x RRDB
generator with 16,697,987 parameters.

| Setting | Initial stage | Paired stage |
|---|---|---|
| Input | Synthetic degradation of high-resolution images | Measured registered pairs |
| Initialization | Upstream ESRGAN generator | Selected initial-stage EMA generator |
| Loss | L1 | L1 / VGG19 perceptual / adversarial, weights 1 / 1 / 0.5 |
| Target sharpening | Enabled | L1 and perceptual targets only |
| Adam learning rate | 0.0002 | 0.0001, generator and discriminator |
| Adam betas; weight decay | 0.9/0.99; zero | Same |
| Planned updates | 50,000 | 10,000 |
| Validation interval | 1,000 | 20 |
| Validation PSNR | Quantized RGB, 4-pixel HR border | Same |
| Batch per GPU | 12 | 12 |
| Patch | 64x64 LR / 256x256 HR | Same |
| Online augmentation | Horizontal flips, no rotation | Same |
| EMA decay | 0.999 | 0.999 |

The recorded runs used four V100 GPUs (global batch 48). The launcher defaults
to one GPU for access, not identical training. Use `--gpus 4` for the recorded
global batch. Initial-stage degradation includes two rounds of blur, resampling,
Gaussian or Poisson noise and JPEG compression, plus a final sinc filter. Exact
ranges are in `legacy/configs/perceptual_pretrain.yaml`. This is a synthetic
training distribution, not a calibrated microscope-noise model.

## Prepare data

Install the core package and [optional framework dependencies](../legacy/README.md).
Raw-pair preparation also needs `itk-elastix` for affine registration and
`albumentations==1.3.1` for the legacy `var_limit` augmentation API. Already prepared
pairs do not need those two packages. Keep this environment separate from inference.

```bash
python -m pip install -r legacy/requirements-preparation.txt
```

The pinned augmentation API is an explicit replay choice. The original random
draws and preprocessing-library version were not recovered. A different
Albumentations version is rejected instead of silently ignoring its arguments.

Use the paired CSV format in `examples/pairs_template.csv`. Choose partitions
first; keep related channels and specimens together. No automatic split is made.

```bash
python legacy/perceptual_prepare.py --manifest data/native_pairs.csv \
  --marker dapi --registration affine --augment-validation \
  --output data/perceptual_dapi
```

This normalizes each uint16 image by its min/max, enlarges LR by cubic
interpolation, and aligns LR to HR with affine Elastix registration. Final
interpolation order is zero. HR remains 2048x2048; LR is linearly resized to
512x512. Inspect registration. Use `--registration none` only for aligned inputs.

One extra training pair receives shared scaling within ±15% and LR noise or
defocus. Historical validation was also augmented; `--augment-validation`
retains that policy. Without it, validation stays unaugmented. Test images are
never augmented. Augmented copies are not independent samples. Blank images
are rejected instead of dividing by zero.

Training HR also receives 0.75x, 0.5x, one-third and shortest-edge-400 variants.
Outputs include `manifest.csv`, `multiscale.csv` and preparation records.
The historical OpenCV loaders decode these PNGs to 8-bit precision. Do not use
this per-image normalization or these loaders for Fidelity.

This safe refactor removes deletion, implicit splitting and site-specific paths.
It does not reproduce the original random draws, exact affine estimates or
optimizer trajectory. `--no-augmentation` is a preparation check, not the full recipe.

## Train one marker

All weights must be supplied locally. The paired stage also requires the
Real-ESRGAN discriminator and VGG19 state dict. Nothing is downloaded implicitly.

```bash
python legacy/perceptual_train.py --stage pretrain --marker dapi \
  --manifest data/perceptual_dapi/manifest.csv \
  --multiscale-manifest data/perceptual_dapi/multiscale.csv \
  --init models/esrgan_initialization.pth --gpus 4 --output runs/dapi_initial
```

Select an initial-stage checkpoint on validation, then train:

```bash
python legacy/perceptual_train.py --stage paired --marker dapi \
  --manifest data/perceptual_dapi/manifest.csv \
  --init models/dapi_initial_selected.pth \
  --init-discriminator models/discriminator.pth --vgg models/vgg19.pth \
  --gpus 4 --output runs/dapi_perceptual
```

Add `--prepare-only` to validate inputs without training. To train afterward,
use a new output directory. Automatic resume and network logging are disabled.
Select the paired checkpoint on validation PSNR, not final test performance.

| Marker | Initial-stage update used | Final paired checkpoint update |
|---|---:|---:|
| DAPI | 1,000 | 640 |
| CD3 | 2,000 | 2,440 |
| CD45 | 10,000 | 400 |
| panCK | 2,000 | 1,540 |

These identify supplied models, not stopping rules for new data. Planned budgets,
observed run lengths and selected steps differ. [Provenance](PERCEPTUAL_PROVENANCE.json)
records hashes and run counts.

## Inference

```bash
w2c predict --input data/prepared_dapi.png --weights models/perceptual_dapi.pth \
  --marker dapi --recipe perceptual --normalization prepared \
  --device cuda --output outputs/perceptual_dapi
```

Request input-intensity and sampling instructions with the weights. `prepared`
means the image is already on the intended intensity scale; the command does not
infer min/max windows or historical whole-slide settings. Uint16 input is divided
by 65535 even when dim, without the old intensity-maximum bit-depth heuristic.

Perceptual clamps RGB outputs before grayscale conversion, as in the historical
enhancer. Fidelity retains its recorded BGR-luminance convention. Both return
normalized uint16 TIFFs. Tiling is approximate; check context and seams.

Sharpness does not establish faithful structure. The recipes differ in data,
preprocessing and initialization, not only loss. The historical Perceptual
collection overlaps Fidelity's measured-confocal test images. Those Perceptual
checkpoints are therefore not independent-test comparators on that cohort.
Use a new held-out cohort for that comparison.
