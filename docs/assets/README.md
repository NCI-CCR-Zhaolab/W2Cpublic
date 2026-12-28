# Figures used in the README

These illustrations accompany the W2C code. They are not example input files,
model weights or a substitute for the underlying evaluation data.

## Workflow

`workflow.svg` is an original, editable schematic of inference with a
marker-specific model. The grids are schematic, not microscopy images. It uses
no BioRender assets or third-party artwork. Fidelity and Perceptual are separate
training configurations; choosing a recipe does not retrain the supplied weights.

## Manuscript panels

The two PNGs are panel A from Figures 3 and 5 of the W2C manuscript, revision 4.12.
Only the surrounding panels were removed. There was no resampling, sharpening,
denoising, recoloring or change to contrast. All pixels in each exported rectangle
were verified against the corresponding manuscript image. The figure labels,
marker keys and scale bars are retained. PNG metadata was removed for web export.

| File | Source | Export rectangle in source pixels |
|---|---|---|
| `fidelity-confocal.png` | Figure 3A: paired-confocal reconstruction | x = 0, y = 0; width 3429, height 2500 |
| `perceptual-widefield.png` | Figure 5A: four-channel widefield application | x = 0, y = 0; width 3900, height 1380 |

The full source images were 3429 × 3810 and 3900 × 3780 pixels, respectively.
The export coordinates are **figure-image pixels**, not microscope coordinates.
Hashes and export details are in [provenance.json](provenance.json).

### Interpretation

- **Figure 3A:** acquired paired confocal images; shared display limits within
  each marker row; low-resolution inputs enlarged for display using
  nearest-neighbor interpolation. Scale bars: 5 µm. These are the examples already
  selected for the manuscript, not new examples selected for the README.
- **Figure 5A:** acquired widefield input and W2C-Perceptual output; separate
  0.5th–99.5th-percentile linear display windows for each channel in each image.
  Scale bars: 20 µm. This illustrates widefield appearance, not the Fidelity
  benchmark or a direct measurement of resolution. The overlay does not imply
  a jointly trained multichannel model.

The figure sources and selection are unchanged. No training, inference or metric
calculation was performed to produce these exports. The complete manuscript
figures include additional comparisons and results not displayed in the README.

For manuscript citation and figure-reuse questions, contact
[Chen Zhao](mailto:chen.zhao@nih.gov). The source-code licenses remain unchanged.
