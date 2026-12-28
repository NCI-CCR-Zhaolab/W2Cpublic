# Software verification

## Manuscript figure and close-up revision: 28 December 2026

- The README now opens with the manuscript's complete Figure 2, copied without
  changing its bytes. The previous schematic is no longer displayed.
- Centered close-ups were added from the existing Figure 3A and 5A panels. All
  four Fidelity markers remain, and both full overview panels remain available.
  The image tiles were copied without resampling or display adjustments.
- All 73 CPU tests passed on the source tree. These include exact file-hash
  checks for five approved PNGs and pixel-for-pixel comparisons of every
  close-up tile against its source panel.
- Lint, the upload scan, documentation links and package builds passed. The
  source archive contains exactly the five approved PNGs; the wheel contains
  neither images nor weights. The rendered README and figures were inspected.
- Model code, training configurations, metric definitions, dependencies and
  licenses are unchanged. No new training, inference or scoring was performed.

## README figure update: 28 December 2026

- All 68 CPU tests passed on the source tree and the installed wheel, including
  checks that the two approved figure
  files are accepted only at their exact paths with the reviewed SHA-256 hashes.
  Changed or additional images are rejected; weights remain excluded.
- Figure 3A and Figure 5A were exported from the manuscript without changing
  their decoded pixels. The exact crop rectangles, source hashes and display
  conventions are recorded in `assets/provenance.json`.
- The workflow SVG is a new static schematic with no third-party artwork,
  external resources or executable content. The rendered diagram and README
  layout were visually checked; relative documentation links were checked.
- Lint, release scan, source archive and wheel builds passed. The source archive
  includes only the two approved PNGs and their documentation. The wheel includes
  neither images nor weights.
- No model operations, training configurations, metric definitions or source-code
  licenses changed. No new scientific results were generated.

See GitHub Actions below for source and installed-wheel checks on the uploaded commit.

## Initial code release checks: 28 December 2026

- All 62 CPU tests passed on the source tree and again on the installed wheel.
  The wheel import location was checked explicitly.
- Lint, source-distribution and wheel builds, CLI startup, relative documentation
  links and the source-file release scan passed.
- The source archive includes both training configurations and their guides.
  Neither archive contains model weights or microscopy images; both retain the
  required license notices.
- GitHub CI now tests the source tree and the built wheel on Python 3.10 and 3.11.
  Checkout and Python setup use pinned releases with the supported Node runtime;
  checkout credentials are not retained for the test steps.
- Continued MIT licensing and retention of third-party notices were approved.
  Model weights remain available by request to Chen Zhao, chen.zhao@nih.gov.

These checks used Python 3.11.8 and PyTorch 2.6.0+cpu. The new repository contains
the same tested model operations, loss functions and training configurations,
with updated repository links and release documentation. Earlier Git history,
weights and research data were not imported. GPU training and biological
benchmarking were not repeated for this upload; earlier checks are listed below
with their dates and scope.

See [GitHub Actions](https://github.com/NCI-CCR-Zhaolab/W2Cpublic/actions) for
checks on each commit. Software tests and the upload scan are not a full security
audit. CodeQL and other hosted security features depend on repository settings;
results from a different repository do not establish their status here.

## Version 0.2.0: 17 December 2026

These are software checks, not new scientific performance results or full
retraining of the manuscript models.

- 62 automated CPU tests passed, including both Perceptual configuration builders,
  cross-split rejection, create-only output and the RGB output convention.
- All eight author-supplied checkpoints loaded: four markers for each recipe.
  CPU/CUDA inference on fixed synthetic 24x28 inputs agreed within 3.5e-6 maximum
  absolute error. This is a crop regression check, not a whole-slide assessment.
- Perceptual inference was compared with the final handoff's actual enhancer
  using all four checkpoints. Uint16 outputs differed by at most one intensity
  count out of 65,535, with FP32, no tiling and no extra pre-padding.
- Both Perceptual CUDA workers completed two training updates, validation,
  checkpoint saving and reload. These execution tests used a reduced generator,
  batch one and random VGG weights; they do not establish training quality.
- The complete synthetic Fidelity prepare/train/predict/evaluate workflow passed
  on CPU and on an NVIDIA L40S.
- Perceptual raw-image preparation passed with synthetic 2048x2048 references:
  affine registration, offline augmentation, multiscale targets, unchanged source
  hashes and refusal to overwrite prior output. Test images stayed unaugmented.
  This used Albumentations 1.3.1, ITK-Elastix 0.23.0 and ITK 5.4.4.post1; it is not
  an assessment of registration accuracy on the biological dataset.
- The upload scan passed with no weights, microscopy images, private absolute
  paths, symlinks or detected credentials in the source folder.

CPU checks used Python 3.11.8 / PyTorch 2.6.0+cpu. CUDA checks used PyTorch
2.6.0+cu124 on an NVIDIA L40S. Optional framework checks used BasicSR 1.4.2 and
TorchVision 0.21.0+cpu (no CUDA TorchVision operators are used by these tests).
The test environment reused existing dependencies read-only; this was not a
fresh dependency-resolution test of every supported operating system.

Full-length convergence, four-GPU distributed replay and exact regeneration of
historical random augmentations were not established by these checks.

## Earlier Fidelity verification: 10 December 2026

The following checks were recorded for version 0.1.0. They are retained as
historical regression evidence, not described as fresh runs of this release.

## Completed checks

| Check | Result |
|---|---|
| Clean Python 3.11 environment; package build/install | Passed |
| Automated tests in CPU and CUDA-enabled installations | 54 passed in each |
| Synthetic preparation → training → prediction → scoring | Passed |
| Synthetic workflow with CUDA training and inference | Passed |
| Full 512x512 DAPI field → 2048x2048 uint16 output on CUDA | Passed |
| Full 23-block RRDB CUDA L1/Adam update, batch 9 | Passed |
| Four-marker CPU/CUDA prediction agreement | Maximum absolute difference below 3.6e-6 |
| Full RRDB architecture parameter count | 16,697,987, as expected |
| Existing primary DAPI, CD3, CD45 and panCK checkpoint loading | Passed |
| Forward parity against BasicSR 1.4.2 on four prepared-image crops | Exact output agreement |
| Same crop outputs with clean PyTorch 2.6.0 CPU versus reference PyTorch 2.1.1 | Identical float-output hashes for all four markers |
| Original 17 image-quality metric definitions versus portable functions | Passed at 1e-7 absolute/relative tolerance |
| One L1/Adam training update versus BasicSR backbone | Exact parameter agreement on the test case |
| Three-channel uint8 validation PSNR versus BasicSR calculation | Exact agreement on the test case |
| Legacy component imports under PyTorch 2.6.0 / TorchVision 0.21.0 / BasicSR 1.4.2 | Passed with documented import alias |
| Retained U-Net discriminator CPU forward pass | Passed |
| Legacy prepare-only launcher; marker isolation and output safety | Passed |
| Lint checks for maintained code and tests | Passed |
| Source distribution and wheel build; third-party licenses in wheel | Passed |
| Weight/data/private-path/symlink upload scan | Passed |
| Git exclusion rules preserve algorithm source files | Passed |
| Existing research package and original copied-source integrity | Passed; no changes required |

The checkpoint tests used each marker's primary validation-selected checkpoint
and one 24x28-pixel low-resolution crop per marker, producing 96x112-pixel outputs.
The checkpoints and microscopy images were read in place; neither was placed in
the public-release folder. Crop parity is a regression check, not a full-cohort
rerun or a proof of whole-slide equivalence. The metric-parity check used a
deterministic numeric reference array and those prediction arrays.

The CPU tests cover dtype precision, image/channel validation, strict checkpoint
loading, EMA priority, marker identity checks, paired augmentation, split boundaries,
train-only normalization, translation direction, metric edge cases, tiled output
with sufficient context, CLI workflows and refusal to overwrite existing output.
The second audit added checks for incomplete CSV rows, mismatched evaluation
cohorts or references, invalid numeric settings, unsupported checkpoint objects
and readable command-line errors. Spreadsheet-style UTF-8 CSV headers are also
accepted and tested. No metric definitions or model operations were
changed by those checks. The optional reference-check script was also verified
with the documented modern TorchVision compatibility alias.
The synthetic training tests use a deliberately tiny network and two updates.
They do not show convergence of the full 23-block model.

The separate GPU check used the installed wheel on a Tesla V100-SXM2-32GB.
It ran the complete tiny workflow, compared all four primary checkpoints on a
fixed synthetic 24x28 input, and enhanced one prepared 512x512 DAPI field through
the normal command-line interface. CPU/CUDA comparison used FP32 with TF32
disabled, accepting relative tolerance 1e-4 and absolute tolerance 5e-5; the
largest observed absolute difference was 3.5763e-6. This is numerical agreement,
not bitwise GPU equality or a biological performance result.

It also completed one L1/Adam update of the full 16,697,987-parameter network
using nine synthetic 64x64 inputs and 256x256 targets. Loss, gradients and updated
parameters were finite. Only the in-memory copy changed; supplied weights were
not overwritten. This checks GPU execution at the recorded training batch/patch
size, not full training convergence or a published runtime benchmark.

## Environments

Clean core test environment: Python 3.11.8, PyTorch 2.6.0+cpu, NumPy 1.26.4,
SciPy 1.17.1, scikit-image 0.25.2, OpenCV 4.11.0, tifffile 2025.12.20,
PyYAML 6.0.4, pytest 8.4.2. Direct runtime constraints are in
`requirements-tested-py311.txt`.

GPU test environment: Python 3.11.8, PyTorch 2.6.0+cu124, CUDA runtime 12.4,
NVIDIA driver 580.196.11 and a Tesla V100-SXM2-32GB. Other direct runtime packages
matched the Python 3.11 constraints. BasicSR and TorchVision were not needed for
the main GPU workflow. A 54-test suite pass in this environment does not mean
every unit test ran on CUDA; the GPU-specific checks are listed separately above.

Reference implementation checks also used the existing Python 3.9.20 / PyTorch
2.1.1 / TorchVision 0.16.1 / BasicSR 1.4.2 research environment, without modifying
it. Python 3.9 is not the supported installation target of the new package.

Optional framework import/CPU component checks used BasicSR 1.4.2 and
TorchVision 0.21.0+cpu installed after the clean core checks. Full framework
CUDA training was not run in that audit. Later Perceptual CUDA execution checks
are listed in the 17 December record above.

## Not established by the 10 December checks

- Full-length retraining, exact optimizer trajectory, or convergence parity.
- Full CUDA execution of the optional legacy framework/GAN training route.
- Whole-slide inference equivalence or physical pixel calibration.
- Biological accuracy, independent-specimen generalization, or optical resolution.

## Repeat the public checks

```bash
python -m pytest -q -p no:cacheprovider
ruff check --no-cache src tests scripts examples legacy/framework_train.py legacy/perceptual_train.py legacy/perceptual_worker.py legacy/perceptual_prepare.py
python scripts/check_release.py
python examples/smoke_test.py --device cuda --output ../w2c_cuda_software_check
```

The last command requires CUDA and a new output directory; use `--device cpu`
for a CPU-only installation.

`scripts/check_reference.py` runs the optional checkpoint/metric regression when
the matching local weights and a trusted BasicSR reference environment are
available. It prints hashes and numerical checks without copying weights or
predictions into the repository. Only use a trusted source file for its
`--original-metrics` option; the selected function definitions are executed.
