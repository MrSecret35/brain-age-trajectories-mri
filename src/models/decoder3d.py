"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 29/03/24
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    # upsample, in_channels, out_channels, act, bias=False, depth=1
    'A_up': [
        ('U', 128, 64, 'relu', False, 1, True),  # 2x2
        ('U', 64, 64, 'relu', False, 1, False),  # 4x4
        ('U', 64, 64, 'relu', False, 1, False),  # 8x8
        ('U', 64, 64, 'relu', False, 1, False),  # 16x16
        ('U', 64, 64, 'relu', False, 1, False),  # 32x32
        ('U', 64, 32, 'relu', False, 1, False),  # 64x64
        ('U', 32, 32, 'relu', False, 1, False),  # 128x128
        ('C', 32, 1, 'tanh', True, 1, False),  # 128x128
    ],

    'A_t': [
        ('U', 128, 64, 'relu', False, 1, True),  # 2x2
        ('U', 64, 64, 'relu', False, 1, True),  # 4x4
        ('U', 64, 64, 'relu', False, 1, True),  # 8x8
        ('U', 64, 64, 'relu', False, 1, True),  # 16x16
        ('U', 64, 64, 'relu', False, 1, True),  # 32x32
        ('U', 64, 32, 'relu', False, 1, True),  # 64x64
        ('U', 32, 32, 'relu', False, 1, True),  # 128x128
        ('C', 32, 1, 'tanh', True, 1, False),  # 128x128
    ],

    # smaller version of A
    'B_up': [
        ('U', 128, 32, 'relu', False, 1, True),  # 2x2
        ('U', 32, 32, 'relu', False, 1, False),  # 4x4
        ('U', 32, 32, 'relu', False, 1, False),  # 8x8
        ('U', 32, 16, 'relu', False, 1, False),  # 16x16
        ('U', 16, 16, 'relu', False, 1, False),  # 32x32
        ('U', 16, 8, 'relu', False, 1, False),  # 64x64
        ('U', 8, 1, 'tanh', True, 1, False),  # 128x128
    ],

    'B_t': [
        ('U', 128, 32, 'relu', False, 1, True),  # 2x2
        ('U', 32, 32, 'relu', False, 1, True),  # 4x4
        ('U', 32, 32, 'relu', False, 1, True),  # 8x8
        ('U', 32, 16, 'relu', False, 1, True),  # 16x16
        ('U', 16, 16, 'relu', False, 1, True),  # 32x32
        ('U', 16, 8, 'relu', False, 1, True),  # 64x64
        ('U', 8, 1, 'tanh', True, 1, False),  # 128x128
    ],

    # mid version of A
    'C_up': [
        ('U', 128, 64, 'relu', False, 1, True),  # 2x2
        ('U', 64, 64, 'relu', False, 1, False),  # 4x4
        ('U', 64, 32, 'relu', False, 1, False),  # 8x8
        ('U', 32, 16, 'relu', False, 1, False),  # 16x16
        ('U', 16, 16, 'relu', False, 1, False),  # 32x32
        ('U', 16, 8, 'relu', False, 1, False),  # 64x64
        ('U', 8, 1, 'tanh', True, 1, False),  # 128x128
    ],

    'C_t': [
        ('U', 128, 64, 'relu', False, 1, True),  # 2x2
        ('U', 64, 64, 'relu', False, 1, True),  # 4x4
        ('U', 64, 32, 'relu', False, 1, True),  # 8x8
        ('U', 32, 16, 'relu', False, 1, True),  # 16x16
        ('U', 16, 16, 'relu', False, 1, True),  # 32x32
        ('U', 16, 8, 'relu', False, 1, True),  # 64x64
        ('U', 8, 1, 'tanh', True, 1, False),  # 128x128
    ]
}

class PrintShape(nn.Module):
    def forward(self, x):
        print(x.shape)
        return x


class Block(nn.Module):
    def __init__(self, upsample, in_channels, out_channels, act='relu', bias=False, depth=1, use_transpose=False):
        super().__init__()

        # kern_same = dict(kernel_size=5, stride=1, padding=2)
        kern_same = dict(kernel_size=3, stride=1, padding=1)
        kern_upsample = dict(kernel_size=4, stride=2, padding=1)

        layers = []
        # layers.append(PrintShape())

        if act == 'relu':
            activation = nn.ReLU
        elif act == 'tanh':
            activation = nn.Tanh
        else:
            activation = nn.Sigmoid
        
        if depth > 1:
            for d in range(depth - 1):
                layers.extend([
                    nn.Conv3d(in_channels, in_channels, **kern_same, bias=bias, padding_mode='reflect'),
                    nn.BatchNorm3d(in_channels),
                    activation()
                ])

        conv = nn.Conv3d(in_channels, out_channels, **kern_same, bias=bias, padding_mode='reflect')

        if upsample and use_transpose:
            conv = nn.ConvTranspose3d(in_channels, out_channels, **kern_upsample, bias=bias)
        elif upsample and not use_transpose:
            conv = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True),
                nn.Conv3d(in_channels, out_channels, **kern_same, bias=bias, padding_mode='reflect')
            )

        layers.extend([
            conv,
            nn.BatchNorm3d(out_channels),
            # PrintShape()
        ])

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.layers = nn.Sequential(*layers)
        self.act = activation()

    def forward(self, x):
        residual = x
        x = self.layers(x)

        if self.in_channels == self.out_channels:
            x += F.interpolate(residual, size=x.shape[2:])

        return self.act(x)


class ResidualDecoder3D(nn.Module):
    def __init__(self, config, target_size, bottleneck_size):
        super().__init__()

        layers = []
        for idx, (upsample, in_channels, out_channels, act, bias, depth, use_transpose) in enumerate(config):
            layers.append(Block(
                upsample=upsample == 'U',
                in_channels=in_channels,
                out_channels=out_channels,
                act=act,
                bias=bias,
                depth=depth,
                use_transpose=use_transpose
            ))

        self.config = config
        self.target_size = target_size
        self.avgpool = nn.AdaptiveAvgPool3d(bottleneck_size)
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        if len(x.shape) == 2:
            # w = int(np.sqrt(x.shape[1]))
            x = x.reshape(x.shape[0], self.config[0][1], 1, 1, 1)

        x = self.avgpool(x)
        x = self.decoder(x)
        x = F.interpolate(x, size=self.target_size, mode='nearest')
        return x


if __name__ == '__main__':
    conf = CONFIGS['A_t']
    decoder = ResidualDecoder3D(**conf)
    print("Decoder:\n", decoder)

    _x = torch.randn(1, 128)
    print(_x.shape)

    with torch.no_grad():
        y = decoder(_x)
    print("y.shape:", y.shape)
