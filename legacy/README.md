# Optional framework training

For **W2C-Perceptual**, use the two-stage instructions in
[PERCEPTUAL.md](../docs/PERCEPTUAL.md). The `perceptual_pretrain.yaml` and
`perceptual_paired.yaml` configurations follow the authors' final handoff.
`perceptual_prepare.py` is its create-only preparation refactor;
`perceptual_train.py` validates one marker and launches either stage.
The underlying model, degradation, paired-loading and discriminator components
are shared with the retained framework code. They are not new architectures.

The `gan.yaml` recipe below is **only the direct-pair GAN benchmark ablation**.
It is not a substitute for either Perceptual stage.

The main package implements the revised L1-only 2D workflow. This directory keeps
the earlier Real-ESRGAN/BasicSR components so that the code release does not hide
the adversarial model's training algorithm.

The retained source files include the fidelity and adversarial training models,
the U-Net discriminator, the uint16 paired loader, and earlier paired/synthetic
loaders. The source modules are unchanged copies from the research snapshot.
They are not automatically imported by the main package. The earlier 8-bit loader
and synthetic-degradation code are used by Perceptual, not by the corrected
paired Fidelity benchmark.

## Framework-based revised fidelity training

Use a separate environment with compatible PyTorch, TorchVision and BasicSR.
The original training environment was PyTorch 2.1.1 / TorchVision 0.16.1 /
BasicSR 1.4.2. The launcher requires PyTorch >=2.6 for restricted checkpoint
loading and supplies a narrow TorchVision import compatibility alias.
Full CUDA execution of this optional historical route is not certified by CPU
unit tests. See the release verification report for what was actually tested.

After installing the main package in that separate environment, install compatible
TorchVision and the BasicSR dependencies. BasicSR's older build can request an
unnecessary isolated framework download. The tested installation sequence was:

```bash
python -m pip install "setuptools>=77" wheel
python -m pip install torchvision==0.21.0 opencv-python==4.11.0.86
python -m pip install addict future lmdb requests tb-nightly tqdm yapf
python -m pip install --no-build-isolation --no-deps basicsr==1.4.2
python -m pip check
```

Use the matching PyTorch/TorchVision CUDA builds for actual framework training.
`legacy/requirements.txt` records the principal versions. Use only local, trusted
weights. The main clean CPU environment does not need these packages.

```bash
python legacy/framework_train.py --manifest data/prepared/manifest.csv \
  --marker dapi --recipe fidelity --init models/esrgan_initialization.pth \
  --output runs/framework_dapi --prepare-only
```

This only checks inputs and writes resolved options. To actually train on a CUDA
GPU, omit `--prepare-only` and choose a **different, new** output directory.
The launcher does not resume or rename existing experiments. TensorBoard and
network logging are disabled. It reads only train/validation pixels, not test pixels.

## Adversarial fine-tuning

The provided `gan` recipe is the documented **revised direct-pair GAN ablation**,
not a verified reconstruction of every historical manuscript panel. It uses L1,
VGG perceptual loss and adversarial loss after fidelity initialization. The
fidelity-only benchmark is a separate model, not this recipe.

```bash
python legacy/framework_train.py --manifest data/prepared/manifest.csv \
  --marker dapi --recipe gan --init models/fidelity_dapi.pth \
  --init-discriminator models/discriminator.pth --vgg models/vgg19.pth \
  --output runs/framework_gan_dapi
```

Generator, discriminator and VGG weights must already exist locally. Downloads
are disabled by the launcher. The supplied VGG weights must match BasicSR's
VGG19 feature extractor. No weights are distributed in this release.

The GAN recipe uses 5,000 updates, batch 12, learning rate 0.0001 (halved at
4,000), EMA 0.999, L1 weight 1, perceptual weight 1 and GAN weight 0.5. Targets
are not sharpened and high-order degradation is disabled. This branch is included
for reproducibility, not as a claim that adversarial training improves quantitative
microscopy fidelity. Validate hallucination risk and marker identity explicitly.
