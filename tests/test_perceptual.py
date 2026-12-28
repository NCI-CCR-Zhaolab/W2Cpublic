import importlib.util
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

from w2c.infer import predict
from w2c.io import write_csv, write_u16
from w2c.model import RRDBNet

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'legacy' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def training_input(tmp_path):
    rng = np.random.default_rng(12)
    rows, multiscale = [], []
    for i in range(14):
        split = 'train' if i < 12 else 'val' if i == 12 else 'test'
        low = rng.random((64, 64), dtype=np.float32)
        high = np.repeat(np.repeat(low, 4, 0), 4, 1)
        for suffix, image in [('low', low), ('high', high)]:
            write_u16(tmp_path / f'{i}_{suffix}.png', image)
        rows.append(dict(pair_id=f'p{i}', field_id=f'f{i}', group_id=f'g{i}', marker='dapi',
                         split=split, lq=f'{i}_low.png', gt=f'{i}_high.png'))
        if split == 'train':
            multiscale.append(dict(parent_pair_id=f'p{i}', gt=f'{i}_high.png'))
    write_csv(tmp_path / 'manifest.csv', rows)
    write_csv(tmp_path / 'multiscale.csv', multiscale)
    weights = tmp_path / 'tiny.pth'
    torch.save({'params_ema': RRDBNet(num_feat=4, num_block=1, num_grow_ch=2).state_dict()}, weights)
    return Namespace(manifest=tmp_path / 'manifest.csv', marker='dapi', stage='pretrain',
                     multiscale_manifest=tmp_path / 'multiscale.csv', init=weights,
                     init_discriminator=None, vgg=None, gpus=1,
                     output=tmp_path / 'run', prepare_only=True)


def test_perceptual_pretrain_settings_and_safety(training_input):
    launcher = module('perceptual_train')
    out = launcher.build_options(training_input)
    cfg = yaml.safe_load((out / 'resolved.yaml').read_text())
    assert cfg['gt_usm'] is True
    assert cfg['train']['total_iter'] == 50000
    assert cfg['train']['optim_g']['lr'] == 0.0002
    assert cfg['datasets']['train']['type'] == 'RealESRGANDataset'
    assert '13_high' not in (out / 'train_images.txt').read_text()
    assert cfg['logger']['use_tb_logger'] is False
    with pytest.raises(FileExistsError):
        launcher.build_options(training_input)


def test_perceptual_paired_is_not_benchmark_gan(training_input):
    args = training_input
    args.stage, args.multiscale_manifest = 'paired', None
    args.init_discriminator = args.vgg = args.init
    out = module('perceptual_train').build_options(args)
    cfg = yaml.safe_load((out / 'resolved.yaml').read_text())
    assert cfg['l1_gt_usm'] is True and cfg['percep_gt_usm'] is True
    assert cfg['gan_gt_usm'] is False and cfg['high_order_degradation'] is False
    assert cfg['train']['total_iter'] == 10000
    assert cfg['val']['val_freq'] == 20
    assert cfg['val']['metrics']['psnr']['crop_border'] == 4
    assert cfg['train']['gan_opt']['loss_weight'] == 0.5


def test_perceptual_rejects_cross_split_multiscale(training_input):
    args = training_input
    alternate = args.manifest.parent / 'invalid_scales.csv'
    write_csv(alternate, [{'parent_pair_id': 'p12', 'gt': '12_high.png'}])
    args.multiscale_manifest = alternate
    with pytest.raises(ValueError, match="marker's training"):
        module('perceptual_train').build_options(args)
    assert not args.output.exists()


def test_perceptual_requires_local_extra_weights(training_input):
    args = training_input
    args.stage, args.multiscale_manifest = 'paired', None
    with pytest.raises(ValueError, match='local'):
        module('perceptual_train').build_options(args)


def test_perceptual_rejects_empty_distributed_batches(training_input):
    args = training_input
    args.gpus = 4
    with pytest.raises(ValueError, match='at least 48'):
        module('perceptual_train').build_options(args)


def test_perceptual_output_uses_historical_rgb_clamp():
    class Example(torch.nn.Module):
        def forward(self, x):
            shape = (x.shape[0], 1, x.shape[2]*4, x.shape[3]*4)
            return torch.cat([torch.full(shape, v) for v in (-0.2, 0.4, 1.2)], dim=1)
    image = np.ones((4, 5), np.float32)
    output = predict(Example(), image, recipe='perceptual')
    expected = cv2.cvtColor(np.tile(np.array([0, 0.4, 1], np.float32), (16, 20, 1)),
                            cv2.COLOR_RGB2GRAY)
    np.testing.assert_array_equal(output, expected)
    assert not np.allclose(output, predict(Example(), image))


def test_preparation_helpers_and_blank_rejection():
    prep = module('perceptual_prepare')
    with pytest.raises(ValueError, match='intensity range'):
        prep.minmax(np.zeros((10, 10)))
    original = np.arange(80, dtype=np.float32).reshape(8, 10)
    assert prep.center_size(original, (4, 6)).shape == (4, 6)
    padded = prep.center_size(original, (12, 14))
    np.testing.assert_array_equal(padded[2:10, 2:12], original)
    variants = list(prep.multiscale(np.arange(1024*1024, dtype=np.uint16).reshape(1024, 1024)))
    assert [x.shape for x in variants] == [(768, 768), (512, 512), (341, 341), (400, 400)]
    assert all(x.dtype == np.uint16 for x in variants)


def test_prepare_only_does_not_read_test_pixels(training_input, monkeypatch):
    launcher = module('perceptual_train')
    read = launcher.read_gray

    def guard(path):
        assert not Path(path).name.startswith('13_')
        return read(path)
    monkeypatch.setattr(launcher, 'read_gray', guard)
    launcher.build_options(training_input)
