"""Prepare one marker for W2C-Perceptual, without changing source images or splits.

This is a safe refactor of the author-supplied preparation steps, not a replay of
the original random split or augmentation draws. It is NOT Fidelity preparation.
"""

import argparse
import importlib.metadata
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image

from w2c.data import read_manifest
from w2c.io import new_directory, read_gray, sha256, write_csv, write_json


def minmax(image):
    image = np.asarray(image, dtype=np.float32)
    low, high = float(image.min()), float(image.max())
    if not np.isfinite(image).all() or high <= low:
        raise ValueError('Image has no finite intensity range; inspect blank or saturated fields')
    return (image - low) / (high - low)


def align_pair(low, high, registration):
    if low.dtype != np.uint16 or high.dtype != np.uint16:
        raise ValueError('Preparation expects native uint16 grayscale images')
    if high.shape != (2048, 2048):
        raise ValueError('This recorded preparation uses 2048x2048 references; no silent HR resizing')
    high, low = minmax(high), minmax(low)
    enlarged = cv2.resize(low, (2048, 2048), interpolation=cv2.INTER_CUBIC)
    if registration == 'affine':
        import itk
        fixed, moving = itk.image_from_array(high), itk.image_from_array(enlarged)
        params = itk.ParameterObject.New()
        affine = params.GetDefaultParameterMap('affine', 4)
        affine['FinalBSplineInterpolationOrder'] = ['0']
        params.AddParameterMap(affine)
        _, transform = itk.elastix_registration_method(
            fixed, moving, parameter_object=params, log_to_console=False)
        enlarged = itk.array_from_image(itk.transformix_filter(moving, transform))
    low_u16 = (minmax(enlarged) * 65535).astype(np.uint16)
    high_u16 = (high * 65535).astype(np.uint16)
    return low_u16, high_u16


def center_size(image, shape):
    result = np.zeros(shape, dtype=image.dtype)
    h, w = min(shape[0], image.shape[0]), min(shape[1], image.shape[1])
    ys, xs = (image.shape[0] - h) // 2, (image.shape[1] - w) // 2
    yd, xd = (shape[0] - h) // 2, (shape[1] - w) // 2
    result[yd:yd+h, xd:xd+w] = image[ys:ys+h, xs:xs+w]
    return result


def augment_pair(low, high):
    import albumentations as A
    # Later releases changed/removed var_limit. Never silently ignore that setting.
    if importlib.metadata.version('albumentations') != '1.3.1':
        raise RuntimeError('Use albumentations==1.3.1 for the documented legacy augmentation API')
    low_float, high_float = low.astype(np.float32) / 65535, high.astype(np.float32) / 65535
    factor = 1 + random.uniform(-0.15, 0.15)

    def scale(image):
        h, w = image.shape
        return center_size(cv2.resize(image, (round(w*factor), round(h*factor)),
                                      interpolation=cv2.INTER_LINEAR), image.shape)

    low_aug, high_aug = scale(low_float), scale(high_float)
    choice = random.choice(['noise', 'defocus'])
    transform = A.GaussNoise(var_limit=(0.01, 0.025), p=1) if choice == 'noise' else A.Defocus(
        radius=(4, 6), alias_blur=(0.1, 0.5), p=1)
    low_aug = transform(image=low_aug)['image']
    high_aug = minmax(high_aug) * (float(high.max()) - float(high.min())) + float(high.min())
    low_aug = cv2.resize(minmax(low_aug), (512, 512), interpolation=cv2.INTER_LINEAR)
    low_aug = minmax(low_aug) * (float(low.max()) - float(low.min())) + float(low.min())
    return (np.clip(low_aug, 0, 65535).astype(np.uint16),
            np.clip(high_aug, 0, 65535).astype(np.uint16), choice, factor)


def save_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.png', array)
    if not ok:
        raise OSError('PNG encoding failed')
    with path.open('xb') as f:
        f.write(encoded.tobytes())


def multiscale(array):
    h, w = array.shape
    # Legacy Pillow decoded uint16 PNGs as mode I. Make that choice explicit.
    image = Image.fromarray(array.astype(np.int32))
    sizes = [(int(w*s), int(h*s)) for s in (0.75, 0.5, 1/3)]
    sizes.append((400, int(h*400/w)) if w < h else (int(w*400/h), 400))
    for size in sizes:
        resized = np.asarray(image.resize(size, resample=Image.Resampling.LANCZOS))
        yield np.clip(resized, 0, 65535).astype(np.uint16)


def run(args):
    rows = [r for r in read_manifest(args.manifest) if r['marker'] == args.marker]
    if not rows or not {'train', 'val'}.issubset({r['split'] for r in rows}):
        raise ValueError('Select one marker with training and validation rows')
    # Detect exact duplicate source files across splits before creating output.
    hashes = {}
    for row in rows:
        for key in ('lq', 'gt'):
            digest = sha256(row[key])
            if digest in hashes and hashes[digest] != row['split']:
                raise ValueError('Byte-identical source image occurs across partitions')
            hashes[digest] = row['split']
    if args.registration == 'affine':
        import itk
        if not hasattr(itk, 'ParameterObject'):
            raise RuntimeError('Install itk-elastix for affine registration')
    if not args.no_augmentation:
        if importlib.metadata.version('albumentations') != '1.3.1':
            raise RuntimeError('Install albumentations==1.3.1 for offline augmentation')
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = new_directory(args.output)
    prepared, provenance, stage1 = [], [], []
    for row in rows:
        low, high = align_pair(read_gray(row['lq']), read_gray(row['gt']), args.registration)
        small = (cv2.resize(minmax(low), (512, 512), interpolation=cv2.INTER_LINEAR)
                 * 65535).astype(np.uint16)
        variants = [('', small, high, 'none', 1.0)]
        augment = row['split'] == 'train' or (row['split'] == 'val' and args.augment_validation)
        if augment and not args.no_augmentation:
            aug_low, aug_high, choice, factor = augment_pair(low, high)
            variants.append(('_aug', aug_low, aug_high, choice, factor))
        for suffix, lq, gt, choice, factor in variants:
            item = {k: row[k] for k in ('pair_id', 'marker', 'field_id', 'group_id', 'split')}
            item['pair_id'] += suffix
            for key, image in [('lq', lq), ('gt', gt)]:
                rel = Path(row['split']) / key / (item['pair_id'] + '.png')
                save_png(out / rel, image)
                item[key] = rel.as_posix()
            prepared.append(item)
            provenance.append({'pair_id': item['pair_id'], 'parent_pair_id': row['pair_id'],
                'lq_sha256': sha256(row['lq']), 'gt_sha256': sha256(row['gt']),
                'augmentation': choice, 'scale_factor': factor})
            if row['split'] == 'train':
                stage1.append({'parent_pair_id': item['pair_id'], 'gt': item['gt']})
                for i, scaled in enumerate(multiscale(gt)):
                    rel = Path('train/multiscale') / f'{item["pair_id"]}_T{i}.png'
                    save_png(out / rel, scaled)
                    stage1.append({'parent_pair_id': item['pair_id'], 'gt': rel.as_posix()})
    write_csv(out / 'manifest.csv', prepared)
    write_csv(out / 'multiscale.csv', stage1)
    write_csv(out / 'source_images.csv', provenance)
    write_json(out / 'preparation.json', {
        'recipe': 'W2C-Perceptual', 'source_manifest_sha256': sha256(args.manifest),
        'marker': args.marker, 'registration': args.registration, 'seed': args.seed,
        'normalization': 'Per-image min/max; not Fidelity train-only fixed normalization',
        'augmentation': not args.no_augmentation,
        'validation_augmented': args.augment_validation and not args.no_augmentation,
        'test_augmented': False, 'output_hr_shape': [2048, 2048], 'output_lr_shape': [512, 512],
        'albumentations_version': importlib.metadata.version('albumentations')
        if not args.no_augmentation else None,
        'note': 'Refactored preparation; supplied splits retained. Does not recreate original random draws.'})
    print(f'Prepared {len(prepared)} pairs in {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--marker', required=True)
    p.add_argument('--registration', choices=['none', 'affine'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--augment-validation', action='store_true',
                   help='Reproduce the historical validation-augmentation policy; never augment test')
    p.add_argument('--no-augmentation', action='store_true', help='Preparation check, not recorded recipe')
    args = p.parse_args()
    if args.no_augmentation and args.augment_validation:
        p.error('--no-augmentation conflicts with --augment-validation')
    try:
        run(args)
    except (ValueError, OSError, ImportError, importlib.metadata.PackageNotFoundError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
