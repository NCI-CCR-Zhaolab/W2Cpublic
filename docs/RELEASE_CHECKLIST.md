# Release checklist

## Before public release

- Retain the approved existing MIT license for W2C-specific code and all upstream
  license texts and attribution. The academic weight-request policy is separate.
- Both author-confirmed configurations are included: W2C-Fidelity and
  W2C-Perceptual. Keep their weight requests, preparation instructions and
  reported results separate. The direct-pair GAN benchmark is not Perceptual.
- Keep the weight-request contact as Chen Zhao, chen.zhao@nih.gov. Provide the
  checkpoint identity, hash, input limits, sampling information and software
  version when fulfilling a request.
- Run the automated tests and `python scripts/check_release.py` on the actual
  upload folder. Do not force-add files ignored by Git.
- GPU inference and short training checks passed on V100 and L40S hardware; see
  `VERIFICATION.md` for their scope. Repeat the smoke test when changing the
  hardware or software environment. Full-length training and the optional
  legacy CUDA route are not certified by these checks.
- Review the repository page and manuscript repository URL before tagging a
  release. Do not invent a manuscript DOI, release DOI or original source commit.

The existing MIT LICENSE and LICENSE-RealESRGAN are retained unchanged. Continued
MIT licensing was confirmed again on 28 December 2026; LICENSE_STATUS.txt and
package metadata reflect that decision. Complete any required institutional
release process before publication. A private or internal repository is not a
public release.

## Clean release history

This repository starts from the finalized release files with a new Git history.
It contains no model weights, raw microscopy datasets or old research-repository commits.
One complete training diagram, two manuscript panels and two matched close-up
layouts are included only as README illustrations. Their sources and unchanged
microscopy pixels are documented in `assets/provenance.json`.
Required source-code attribution and license notices are retained. Do not merge
old repository history into this repository. Keep future weights and generated
outputs outside commits, and check all branches before changing visibility.

## Security scan configuration

This release contains Python and GitHub Actions workflow files, but no C/C++
source. Configure security analysis for the languages present. Repository or
organization settings may control which scans are available; passing software
tests does not mean that a security scan has run. Check the actual scan results
before describing their status.

## What the automated checks can establish

Unit and workflow tests check dtype handling, image dimensions, checkpoint format,
EMA loading, marker/group restrictions, paired cropping, registration direction,
metrics, tiling, CLI behavior, overwrite prevention and a short training run.
The separate reference check can compare an available checkpoint against BasicSR
and the recorded metric definitions. The release scan rejects weights, unapproved
microscopy files, symlinks, obvious secrets and lab-specific absolute paths.
Only the five explicitly named, hash-verified figure PNGs are permitted. Adding a
file elsewhere, changing an approved PNG or copying a new image into the same directory
does not bypass the check.

These checks do not establish optical resolution, specimen independence, biological
accuracy, convergence of retraining, or equivalence on every whole-slide acquisition.
They are software checks, not new scientific benchmark results.

## What is deliberately not included

No trained or initialization weights, raw patient/animal datasets, lab image collections,
private notebooks, manuscript drafts, correspondence, cluster job files, access
tokens, FRCE links, or generated prediction files. Synthetic test data are created
at runtime outside the source tree. Existing scientific source files are not edited
by this release preparation.
Only the five approved figure PNGs are included. Raw images, complete results
figures and the manuscript document remain outside the repository.
