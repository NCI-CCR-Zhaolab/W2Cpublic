# Figures used in the README

These illustrations accompany the W2C code. They are not example input files,
model weights or a substitute for the underlying evaluation data.

## Training figure

`training-strategies.png` is the complete Figure 2 from the W2C manuscript,
revision 4.12, copied without changing the file. It replaces the generic workflow
schematic at the top of the README. The green direct-pair GAN branch is a separate
benchmark comparator, not a third W2C configuration.

The previous `workflow.svg` is retained as an unused schematic; it is not shown
in the current README.

## Manuscript panels

The two overview PNGs are panel A from Figures 3 and 5 of the same manuscript.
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

## Matched close-ups

`fidelity-details.png` and `perceptual-details.png` show the centered half of each
image's width and height. The crop rule is identical across corresponding panels;
no new fields were selected. These layouts make the existing details easier to
compare at normal browser size.

- The README displays the full six-column Fidelity comparison, with all four
  markers and the original scale bars. The earlier `fidelity-details.png` layout
  is retained here but is no longer displayed on the main page.
- The README displays the Perceptual close-up, retaining the same widefield pair
  and four-channel color key. A link below it opens the full view with scale bars.
- Image tiles are copied pixel for pixel from the overview PNGs. Only titles,
  marker labels and layout are new. No resizing, contrast changes, sharpening,
  denoising or recoloring were applied to the tiles.
- The close-ups omit scale bars rather than introduce a new calibration. The
  overview panels retain their original scale bars. Cropping is a display change,
  not an additional resolution gain.

The manifest lists each source rectangle and its position in the new layout.
Automated tests verify that every close-up tile has exactly the same decoded
pixels as its source. These coordinates refer to the rendered figure, not raw
microscope images.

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
