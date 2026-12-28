"""4x RRDBNet, adapted from BasicSR 1.4.2 (Apache-2.0).

Copyright 2018-2022 BasicSR Authors. See licenses/BasicSR-Apache-2.0.txt.
Modified for this release: standalone imports, fixed 4x scale, input checks.
Parameter names and forward operations retain upstream checkpoint compatibility.
RRDB is the published ESRGAN architecture, not a new W2C architecture.
"""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        for i in range(1, 6):
            layer = nn.Conv2d(
                num_feat + (i - 1) * num_grow_ch, num_grow_ch if i < 5 else num_feat, 3, 1, 1
            )
            nn.init.kaiming_normal_(layer.weight, a=0, mode="fan_in")
            layer.weight.data *= 0.1
            nn.init.constant_(layer.bias, 0)
            setattr(self, f"conv{i}", layer)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    scale = 4

    def __init__(self, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        if any(not isinstance(v, int) or v <= 0 for v in (num_feat, num_block, num_grow_ch)):
            raise ValueError("Network widths and block count must be positive integers")
        self.config = dict(num_feat=num_feat, num_block=num_block, num_grow_ch=num_grow_ch)
        self.conv_first = nn.Conv2d(3, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*(RRDB(num_feat, num_grow_ch) for _ in range(num_block)))
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected N x 3 x H x W input")
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))
