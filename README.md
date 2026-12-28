# W2C: Widefield2Confocal

**Marker-specific fluorescence image enhancement.**

[![Software tests](https://github.com/NCI-CCR-Zhaolab/W2Cpublic/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/NCI-CCR-Zhaolab/W2Cpublic/actions/workflows/tests.yml)

[Install](#install) · [Enhance an image](#enhance-an-image) ·
[Train a model](#train-a-marker-specific-model) · [Request weights](models/README.md) ·
[Manuscript examples](#examples-from-the-manuscript)

W2C enhances 2D fluorescence images using a separate model for each marker.
Both training configurations use the published ESRGAN RRDB generator and enlarge
the image grid by four in X and Y.

[![Manuscript Figure 2: the W2C-Fidelity and W2C-Perceptual training strategies, with a separate direct-pair GAN comparator.](docs/assets/training-strategies.png)](docs/assets/training-strategies.png)

*Training strategies from manuscript Figure 2. The green direct-pair GAN branch
is a benchmark comparator, not a third W2C configuration. Click to enlarge.*

This repository contains image preparation, training, inference and image-quality
evaluation code for two marker-specific training configurations:

| Configuration | Training objective | Instructions |
|---|---|---|
| **W2C-Fidelity** | Reference-image agreement using measured low/high-resolution pairs and intensity-error loss | [Fidelity workflow](#train-a-marker-specific-model) |
| **W2C-Perceptual** | Sharp boundaries and texture using synthetic-degradation pretraining, then paired pixel/perceptual/adversarial training | [Perceptual workflow](docs/PERCEPTUAL.md) |

Both use the same RRDB generator. Their data preparation and training differ;
they are not interchangeable inference presets or a loss-only comparison.
Measured confocal reconstruction and transfer to acquired widefield images are
separate evaluation tasks. A sharper appearance does not establish more accurate detail.

**Weights are available for academic research upon reasonable request. Contact
[Chen Zhao, chen.zhao@nih.gov](mailto:chen.zhao@nih.gov).** No model weights, raw
microscopy datasets, or manuscript documents are included. The selected figure
panels below are illustrations from the manuscript, not downloadable test data.

## Examples from the manuscript

### Fidelity: reconstruction of paired confocal images

The same regions are shown from the acquired low-resolution input through to the
measured high-resolution reference. Separate models were trained for DAPI, CD3,
CD45 and panCK.

[![Matched close-ups from Figure 3A: low-resolution input, W2C-Fidelity and measured high-resolution reference for DAPI, CD3, CD45 and panCK.](docs/assets/fidelity-details.png)](docs/assets/fidelity-details.png)

*Centered close-ups from Figure 3A. Each shows half the width and height of the
original panel, with unchanged display limits. Low-resolution inputs use
nearest-neighbor enlargement for display only. The full comparison below retains
the other methods and scale bars.*

<details>
<summary>View the full Figure 3A comparison, including other methods</summary>

[![Manuscript Figure 3A: matched DAPI, CD3, CD45 and panCK crops showing low-resolution input, bicubic interpolation, DFCAN, fine-tuned FluoResFM, W2C-Fidelity and the measured high-resolution reference.](docs/assets/fidelity-confocal.png)](docs/assets/fidelity-confocal.png)

*Figure 3A. Display limits are shared within each marker row. Low-resolution
inputs are enlarged by nearest-neighbor interpolation for display only. Scale
bars: 5 µm. Click the figure to view it at full resolution.*

</details>

### Perceptual: application to widefield images

Each channel is enhanced with its matching W2C-Perceptual model, then combined
for display. This is a separate widefield application, not the paired-confocal
Fidelity comparison above.

[![Matched central close-ups from Figure 5A: widefield input and W2C-Perceptual, with DAPI in blue, panCK in green, CD3 in yellow and CD45 in red.](docs/assets/perceptual-details.png)](docs/assets/perceptual-details.png)

*Centered close-ups from Figure 5A, showing half the width and height of each
original panel. The paper's separate 0.5th–99.5th-percentile display windows for
each channel in each image are unchanged. This illustrates appearance, not an
intensity-matched comparison or a measurement of optical resolution.*

<details>
<summary>Full Figure 5A view with scale bars</summary>

[![Manuscript Figure 5A: the same four-channel widefield region before and after W2C-Perceptual.](docs/assets/perceptual-widefield.png)](docs/assets/perceptual-widefield.png)

*Original manuscript panel. Scale bars: 20 µm. The same display conventions apply
to the overview and close-ups.*

</details>

Only the crop and layout changed; microscopy pixels were not altered. The full
panels retain their original labels and scale bars. See
[figure sources and export details](docs/assets/README.md).

## Install

Run these commands from the downloaded repository folder, using Python 3.10 or
3.11 in a new environment. Install the PyTorch build appropriate
for your hardware first; see the [official instructions](https://pytorch.org/get-started/locally/).
The following Linux commands select the CPU build used for release tests:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
w2c --help
```

For GPU use, choose a supported CUDA-enabled PyTorch build and pass `--device cuda`.
The core package does not require BasicSR, TorchVision, Cellpose, or a cluster scheduler.
CPU inference works; training the full model normally needs a suitable GPU.
For the tested Python 3.11 runtime versions, add
`-c requirements-tested-py311.txt` to the package installation command.

To check the entire workflow without requesting weights, run:

```bash
python examples/smoke_test.py --output ../w2c_software_check
```

Choose an unused output path. This generates synthetic data and runs two updates
of a tiny network. It tests software, not restoration quality. Add `--device cuda`
to test a CUDA installation. Keep generated outputs out of the public upload.

## Enhance an image

Request the matching marker checkpoint and its input preparation instructions.
Place the checkpoint in `models/`. For an image **already prepared with the
model's training normalization**:

```bash
w2c predict --input data/prepared_dapi.png --weights models/dapi.pth \
  --marker dapi --recipe fidelity --normalization prepared --device cpu --output outputs/dapi_example
```

This creates a 16-bit `enhanced.tif` and a `provenance.json` record. The TIFF stores
normalized target intensity, not calibrated photon counts. Outputs always go to
a **new directory**; existing files are not replaced.

For an unprepared image, use `--normalization fixed --low VALUE --high VALUE`
with the **input limits supplied for that model**. Do not calculate new limits
from each test image for Fidelity. Perceptual preparation uses a different,
per-image intensity convention; follow [its instructions](docs/PERCEPTUAL.md).
Use `--recipe perceptual` with Perceptual weights. This selects the documented
output-channel convention; it does not change weights or retrain the network.
Any resizing must also match the model's acquisition setup.

Inputs must be grayscale PNG or single-plane TIFF. Select the marker channel
before calling W2C. Color images and volume stacks are rejected to prevent silent
channel mixing. See [image conventions](docs/IMAGE_CONVENTIONS.md).

For large images, `--tile 128 --halo 32` reduces memory use but is approximate.
Check tiled output against full-frame inference before quantitative use.

## Train a marker-specific model

1. Create a paired-image manifest using [the template](examples/pairs_template.csv).
   Choose train, validation and test partitions **before training**, with linked
   channels and independent specimen groups kept together.
2. Verify that each low/high pair covers the same physical area. Prepare measured
   uint16 pairs using fixed training-only normalization:

   ```bash
   w2c prepare --manifest data/pairs.csv --registration translation --output data/prepared
   ```

3. Train one marker. The recorded primary recipe uses an upstream ESRGAN
   initialization checkpoint, obtained separately:

   ```bash
   w2c train --manifest data/prepared/manifest.csv --config configs/fidelity_x4.yaml \
     --marker dapi --init models/esrgan_initialization.pth --device cuda --output runs/dapi
   ```

Use a new output directory for each marker and training repeat. `best.json` names
the checkpoint selected on validation images, never test images. `--from-scratch`
is a separate experiment, not the recorded initialization. Automatic resume is
not implemented; checkpoints remain available if a run is interrupted.

See [training details](docs/TRAINING_AND_EVALUATION.md) for the full recipe and
selection rule. This refactored trainer is not a bitwise replay of historical
runs. The author-confirmed two-stage Perceptual recipe and optional framework route
are in [legacy/](legacy/README.md); ordinary inference does not need BasicSR.
The `gan` benchmark recipe in that directory is a separate ablation, **not**
W2C-Perceptual.

## Evaluate registered pairs

List predictions and their fixed references in an
[evaluation manifest](examples/evaluation_template.csv). All compared methods
must use the same pair set and reference for each pair.

```bash
w2c evaluate --manifest data/evaluation.csv --border 16 --output outputs/scores
```

The output contains per-field PSNR, SSIM, intensity error, foreground/background
measures, and frequency consistency. It does not silently align, resize, or
normalize predictions to improve their scores. Bright-pixel F1 is **not** a
cell-detection score. Use registered pairs with consistent intensity scaling.

## Software checks

Developers can install the test tools and run the checks below. No lab data or
weights are needed. See [verification results](docs/VERIFICATION.md) for coverage
and remaining limitations.

Run the upload scan on the release folder. It accepts only the two approved,
hash-verified manuscript PNGs; other locally added images and all weights are
rejected, even when Git ignores them.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q -p no:cacheprovider
ruff check --no-cache src tests scripts examples legacy/framework_train.py legacy/perceptual_train.py legacy/perceptual_worker.py legacy/perceptual_prepare.py
python scripts/check_release.py
```

## Repository layout

```text
src/w2c/       Main 2D implementation and command-line interface
configs/       W2C-Fidelity training recipe
models/        Weight-request instructions; no weights
examples/      CSV templates and a synthetic workflow example
tests/         Automated software tests
scripts/       Release and reference-implementation checks
legacy/        Framework components, both Perceptual stages and preparation
docs/          Image conventions, methods, and release verification
docs/assets/   Workflow diagram and two approved manuscript figure panels
licenses/      Unchanged third-party license texts
```

## Scope and limitations

- Train and use a separate model for each marker. A marker name on the command
  line is not proof that an unlabeled historical checkpoint is the correct one.
- Fourfold enlargement describes output sampling, not a measured fourfold
  improvement in optical resolving power. Inspect structures and artifacts.
- Grouped manifest checks cannot recover unknown specimen identities. More fields
  from one specimen are not additional independent specimens.
- Improved scores on paired confocal data do not guarantee improvement on a new
  widefield acquisition. Validate transfer before biological measurements.
- This is the 2D release. Experimental 3D methods and third-party comparator
  implementations are not bundled. This code is not a clinical diagnostic tool.

## Attribution and release status

Please cite [ESRGAN (Wang et al., 2018)](https://arxiv.org/abs/1809.00219),
[Real-ESRGAN (Wang et al., 2021)](https://arxiv.org/abs/2107.10833), and
[BasicSR](https://github.com/XPixelGroup/BasicSR) for their contributions.
W2C manuscript citation details will be added when available; no publication
identifier is claimed here. See [third-party notices](THIRD_PARTY_NOTICES.md).

W2C-specific source code is available under the existing [MIT license](LICENSE).
Included third-party code retains its own licenses and attribution. Model weights
are not included; request them from Chen Zhao at chen.zhao@nih.gov. The weight-request
policy is separate from the source-code license. See the
[release checklist](docs/RELEASE_CHECKLIST.md) and [license status](LICENSE_STATUS.txt).
