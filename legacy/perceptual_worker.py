"""Internal CUDA worker. Use perceptual_train.py, not this file directly."""

import argparse
import os
from pathlib import Path
import sys


def setup_framework(vgg=None):
    import torch
    import torchvision.transforms.functional as functional

    if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) < (2, 6):
        raise RuntimeError('PyTorch >=2.6 is required for restricted checkpoint loading')
    sys.modules.setdefault('torchvision.transforms.functional_tensor', functional)

    def refuse_download(*args, **kwargs):
        raise RuntimeError('Automatic downloads are disabled; supply local weights')

    torch.hub.download_url_to_file = refuse_download
    torch.hub.load_state_dict_from_url = refuse_download
    import basicsr.utils.download_util as download_util
    import basicsr.archs.vgg_arch as vgg_arch
    import realesrgan.archs  # noqa: F401
    import realesrgan.data  # noqa: F401
    import realesrgan.models  # noqa: F401

    download_util.download_url_to_file = refuse_download
    if vgg:
        vgg_arch.VGG_PRETRAIN_PATH = str(Path(vgg).resolve())
    return vgg_arch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-directory', type=Path, required=True)
    p.add_argument('--vgg')
    args = p.parse_args()
    out = args.run_directory.resolve()
    if not (out / 'input_provenance.json').is_file():
        p.error('Run perceptual_train.py first')
    if int(os.environ.get('LOCAL_RANK', '0')) == 0:
        # Refuse an accidental second launch into an existing experiment.
        with (out / 'training_started.txt').open('x') as f:
            f.write('Created by the Perceptual worker; automatic resume is disabled.\n')
    setup_framework(args.vgg)
    from perceptual_pipeline import train_pipeline

    os.chdir(out)
    launcher = 'pytorch' if int(os.environ.get('WORLD_SIZE', '1')) > 1 else 'none'
    sys.argv = [__file__, '-opt', str(out / 'resolved.yaml'), '--launcher', launcher]
    train_pipeline(str(out))


if __name__ == '__main__':
    main()
