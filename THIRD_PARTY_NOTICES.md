# Third-party attribution

## BasicSR and ESRGAN

`src/w2c/model.py` is a standalone adaptation of
[BasicSR 1.4.2 RRDBNet](https://github.com/XPixelGroup/BasicSR/blob/v1.4.2/basicsr/archs/rrdbnet_arch.py).
Copyright 2018–2022 BasicSR Authors; Apache-2.0. The full license is retained
in `licenses/BasicSR-Apache-2.0.txt`.

Changes: remove framework registration and utility dependencies, restrict to the
4x three-channel network, add validation, and keep the parameter names and forward
operations compatible. Initialization logic for dense blocks is implemented locally.
W2C does not claim invention of RRDBNet.

Wang X, Yu K, Wu S, et al. **ESRGAN: Enhanced Super-Resolution Generative
Adversarial Networks.** ECCV Workshops, 2018.
https://arxiv.org/abs/1809.00219

## Real-ESRGAN

The retained modules in `legacy/realesrgan/` come from the W2C research snapshot
adapted from Real-ESRGAN. Copyright (c) 2021 Xintao Wang; BSD-3-Clause. The full
license is retained in `licenses/Real-ESRGAN-BSD-3-Clause.txt`. These source modules
are preserved unchanged; their W2C-specific uint16 loader is identified in its
docstring. The new launcher is separate. Upstream project:
https://github.com/xinntao/Real-ESRGAN

Wang X, Xie L, Dong C, Shan Y. **Real-ESRGAN: Training Real-World Blind
Super-Resolution with Pure Synthetic Data.** ICCV Workshops, 2021.
https://arxiv.org/abs/2107.10833

The separate upstream initialization and perceptual/discriminator weights are
not distributed here. Importing a dependency does not transfer authorship or
change its license. PyTorch, NumPy, SciPy, scikit-image, OpenCV, tifffile and PyYAML
are installed as dependencies, not vendored copies.

W2C-specific contributions include microscopy preparation, marker-specific use,
uint16 loading, training configurations and evaluation. The license status for
those contributions is stated in `LICENSE_STATUS.txt`.

`legacy/perceptual_pipeline.py` is the author-supplied training-loop adaptation
of BasicSR. It retains the actual-loader-length iteration calculation from the
final handoff. BasicSR's Apache-2.0 license and attribution apply to its upstream
code. The new Perceptual launchers and preparation refactor are separate files.
Prepared data, logs, weights and the private handoff runtime are not included.
