"""Create-only launcher for the two author-confirmed W2C-Perceptual stages."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from w2c.checkpoint import load_checkpoint
from w2c.data import read_manifest
from w2c.io import new_directory, read_gray, sha256, write_json


def build_options(args):
    if args.gpus < 1:
        raise ValueError("--gpus must be positive")
    rows = read_manifest(args.manifest)
    subsets = {s: [r for r in rows if r['marker'] == args.marker and r['split'] == s]
               for s in ('train', 'val')}
    if not all(subsets.values()):
        raise ValueError("The selected marker needs both training and validation pairs")
    seen_hashes = {}
    for split, subset in subsets.items():
        for row in subset:
            for key in ('gt', 'lq'):
                digest = sha256(row[key])
                if digest in seen_hashes and seen_hashes[digest] != split:
                    raise ValueError("Byte-identical images occur across training and validation")
                seen_hashes[digest] = split
            low, high = read_gray(row['lq']), read_gray(row['gt'])
            if low.dtype not in (np.uint8, np.uint16) or high.dtype not in (np.uint8, np.uint16):
                raise ValueError("Perceptual training requires prepared integer PNG images")
            if any(Path(row[k]).suffix.lower() != '.png' for k in ('gt', 'lq')):
                raise ValueError("Use prepared PNG pairs for the historical decoding convention")
            if high.shape != (low.shape[0] * 4, low.shape[1] * 4):
                raise ValueError("Perceptual pairs must have a 4x size ratio")
            if split == 'train' and min(low.shape) < 64:
                raise ValueError("Training inputs must contain a 64x64 LR patch")
    init = Path(args.init).resolve()
    load_checkpoint(init)  # Restricted loading and architecture validation.
    weight_paths = {'generator': init}
    if args.stage == 'paired':
        if not args.init_discriminator or not args.vgg:
            raise ValueError("Paired training needs local --init-discriminator and --vgg files")
        for name, value in [('discriminator', args.init_discriminator), ('vgg', args.vgg)]:
            path = Path(value).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            weight_paths[name] = path
    elif args.init_discriminator or args.vgg:
        raise ValueError("The initial L1 stage does not use discriminator or VGG weights")

    cfg_path = Path(__file__).parent / 'configs' / f'perceptual_{args.stage}.yaml'
    options = yaml.safe_load(cfg_path.read_text())
    batch = options['datasets']['train']['batch_size_per_gpu']
    pretrain_paths = []
    if args.stage == 'pretrain':
        if not args.multiscale_manifest:
            raise ValueError("Initial training needs --multiscale-manifest from perceptual_prepare.py")
        parents = {r['pair_id'] for r in subsets['train']}
        meta_path = Path(args.multiscale_manifest).resolve()
        with meta_path.open(newline='', encoding='utf-8-sig') as f:
            records = list(csv.DictReader(f))
        if not records or any(set(r) != {'parent_pair_id', 'gt'} for r in records):
            raise ValueError("Multiscale CSV needs parent_pair_id,gt columns")
        for row in records:
            if row['parent_pair_id'] not in parents:
                raise ValueError("Multiscale images must belong to this marker's training pairs")
            path = (meta_path.parent / row['gt']).resolve()
            if not path.is_file() or any(c.isspace() for c in str(path)):
                raise ValueError("Stage-one image paths must exist and cannot contain whitespace")
            image = read_gray(path)
            if image.dtype not in (np.uint8, np.uint16) or path.suffix.lower() != '.png':
                raise ValueError("Multiscale targets must be integer PNG images")
            if sha256(path) in seen_hashes and seen_hashes[sha256(path)] == 'val':
                raise ValueError("A multiscale target duplicates a validation image")
            pretrain_paths.append(str(path))
        if len(set(pretrain_paths)) != len(pretrain_paths):
            raise ValueError("Repeated stage-one image path")
    elif args.multiscale_manifest:
        raise ValueError("Paired training does not use a multiscale manifest")
    n_train = len(pretrain_paths) if args.stage == 'pretrain' else len(subsets['train'])
    if n_train < batch * args.gpus:
        raise ValueError(f"Need at least {batch * args.gpus} training images for this batch/GPU count")
    if any(', ' in r[k] or '\n' in r[k] or '\r' in r[k]
           for subset in subsets.values() for r in subset for k in ('gt', 'lq')):
        raise ValueError("Framework metadata cannot encode comma-space or line breaks in paths")

    out = new_directory(args.output).resolve()
    options['name'] = f'w2c_perceptual_{args.marker}_{args.stage}'
    options['num_gpu'] = args.gpus
    options['path']['pretrain_network_g'] = str(init)
    if args.stage == 'paired':
        options['path']['pretrain_network_d'] = str(weight_paths['discriminator'])
    for split, subset in subsets.items():
        meta = out / (split + '_images.txt')
        with meta.open('x') as f:
            if split == 'train' and args.stage == 'pretrain':
                f.write('\n'.join(pretrain_paths) + '\n')
            else:
                f.write('\n'.join(r['gt'] + ', ' + r['lq'] for r in subset) + '\n')
        options['datasets'][split]['meta_info'] = str(meta)
    with (out / 'resolved.yaml').open('x') as f:
        yaml.safe_dump(options, f, sort_keys=False)
    write_json(out / 'input_provenance.json', {
        'recipe': 'W2C-Perceptual', 'stage': args.stage, 'marker': args.marker,
        'manifest_sha256': sha256(args.manifest),
        'multiscale_manifest_sha256': sha256(args.multiscale_manifest)
        if args.multiscale_manifest else None,
        'weights_sha256': {k: sha256(v) for k, v in weight_paths.items()},
        'gpus': args.gpus, 'batch_per_gpu': batch, 'global_batch': batch * args.gpus,
        'test_pixels_read': False, 'prepare_only': args.prepare_only,
    })
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--marker', required=True)
    parser.add_argument('--stage', choices=['pretrain', 'paired'], required=True)
    parser.add_argument('--multiscale-manifest')
    parser.add_argument('--init', required=True)
    parser.add_argument('--init-discriminator')
    parser.add_argument('--vgg')
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    if not args.prepare_only:
        import torch
        if torch.cuda.device_count() < args.gpus:
            parser.error('Not enough visible CUDA GPUs; use --prepare-only for input checks')
    try:
        out = build_options(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.prepare_only:
        print(f'Prepared {out / "resolved.yaml"}; no training started')
        return
    worker = Path(__file__).with_name('perceptual_worker.py').resolve()
    command = [sys.executable]
    if args.gpus > 1:
        command += ['-m', 'torch.distributed.run', '--standalone',
                    f'--nproc_per_node={args.gpus}']
    command += [str(worker), '--run-directory', str(out)]
    if args.vgg:
        command += ['--vgg', str(Path(args.vgg).resolve())]
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    subprocess.run(command, check=True, env=env)


if __name__ == '__main__':
    main()
