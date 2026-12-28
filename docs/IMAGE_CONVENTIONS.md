# Image conventions

## What the model expects

The released architecture is a 4x XY model with three input and output channels.
Each grayscale marker image is repeated into three identical input channels.
The three outputs are combined as `0.114*channel0 + 0.587*channel1 + 0.299*channel2`,
then clipped to [0,1]. This is the fixed BGR-luminance reduction used by the
revised evaluator, not an interchangeable channel mean.

Load `params_ema` when present, otherwise `params` or a bare tensor state dict.
Loading is strict. The CLI verifies the marker when a new-format checkpoint
contains a marker label. Historical weights have no reliable embedded marker
identity; obtain that information from the provider.

## Intensity handling

Prepared uint16 images are divided by 65535 without first reducing them to uint8.
Prepared uint8 images are divided by 255. Float images must already be finite
and in [0,1]. Scientific use should retain the original bit depth.

PNG and uncompressed or deflate-compressed TIFF work with the core dependencies.
Some TIFF compressions, including LZW and JPEG, require a compatible `imagecodecs`
installation. If the decoder reports that it is missing, install that optional
dependency or export a lossless, uncompressed TIFF; do not reduce the bit depth.

For the revised measured-pair preparation, low- and high-resolution domains have
separate intensity limits per marker. The 0.1 and 99.9 percentiles are estimated
from **training fields only**: stride-two samples from adapted low-resolution
images and stride-eight samples from references. Limits are then fixed for
validation and test images. Prepared outputs are quantized to uint16.

At inference, only the low-resolution input limits are needed. Do not estimate
them from the high-resolution test target or from each image separately.
Request the model's normalization file together with its weights. The output is
in normalized target-domain units; clipping and quantization prevent exact
recovery of raw intensities outside the fitted range.

## Geometry and registration

The measured pairs must depict the same area and orientation. `prepare` retains
the reference grid, estimates a translation on the native low-resolution grid,
shifts only the low-resolution image, and area-resizes it to one quarter of the
reference dimensions. It does not rotate, deform, or sharpen the reference.
The reference dimensions must be divisible by four; there is no silent crop.

With `--registration translation`, phase correlation estimates a high-to-low
shift; the inverse shift is applied to the low-resolution input. The registration
uses the pair's reference and is an evaluation-data preparation step, **not**
something required when enhancing a new image without a reference.

Related channels can share a shift: set their `registration_driver` to the
`pair_id` of a suitable channel in the same field and split. All channels sharing
a driver must have the same native grids. Otherwise each pair is registered
independently. Review `registration.csv` and image overlays. Translation cannot
correct local distortion, bad correspondence, defocus, or poor signal.

`--registration none` means registration is already established; it is not proof
that a pair is aligned. The same physical area must still be confirmed.

The historical paired-confocal cohort used 568x568 native inputs and 2048x2048
references, adapted to a 512x512-to-2048x2048 task. An arbitrary 512x512 image
from a different field of view is not necessarily equivalent. Physical pixel
spacing and field of view must come from acquisition records. The output TIFF
does not invent physical calibration or preserve all acquisition metadata.

## Tiling

Tile and halo sizes are in low-resolution pixels. Each tile receives neighboring
context and only its central prediction is retained. A small halo does not cover
the full receptive field of a 23-block RRDB network. Therefore tiled output can
differ from full-frame output even if there are no obvious seams. Full-frame
inference is the reference behavior. Report tile and halo when using tiling.

## What is not automatic

There is no channel guessing, per-image contrast stretching, color conversion,
reference-dependent prediction rescaling, multipage TIFF projection, or optical
pixel-size inference. The acquisition-specific whole-widefield affine/B-spline
adapter from earlier experiments is not a universal deployment recipe and is
not silently applied by this package.
