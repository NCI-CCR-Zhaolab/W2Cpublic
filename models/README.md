# Model weights

W2C model weights are available for academic research upon reasonable request.
Please contact **Chen Zhao: [chen.zhao@nih.gov](mailto:chen.zhao@nih.gov)**.

Specify the marker, imaging modality, intended use, and whether you need the
W2C-Fidelity or W2C-Perceptual model. Both have separate DAPI, CD3, CD45 and panCK
checkpoints. Request the checkpoint SHA-256,
input normalization limits, input sampling information, and code/configuration
version together with the weights. Different model versions are not interchangeable.

Place weights received from the lab here for local use. No weights are included
in this repository. The software does not download weights. Weight files are ignored
by Git, and `scripts/check_release.py` rejects them in an upload bundle.

The same rule applies to upstream initialization, discriminator, and perceptual
network weights: they are not bundled here. Obtain any needed files separately
and comply with their providers' terms.

The recorded checkpoint identifiers and hashes are listed in
[Fidelity provenance](../docs/SOURCE_PROVENANCE.json) and
[Perceptual provenance](../docs/PERCEPTUAL_PROVENANCE.json). These are identifiers,
not weights or a promise that a model generalizes to a different acquisition.
