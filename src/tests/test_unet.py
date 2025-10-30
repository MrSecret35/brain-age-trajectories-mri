import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_segmentation_3d as seg3d
from torch_segmentation_3d.models.unet.decoder import DecoderBlock

def forward(self, x, skip=None):
    x = F.interpolate(x, scale_factor=2, mode="nearest")

    if skip is not None:
        print(x.shape, skip.shape)
        if skip.shape != x.shape and not self.exact:
            x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)

    x = self.conv1(x)
    x = self.conv2(x)
    return x

if __name__ == '__main__':
    print("torch version: ", torch.__version__)
    print("torch_segmentation_3d version: ", seg3d.__version__)

    # DecoderBlock.forward = forward
    model = seg3d.models.Unet(encoder_name="resnet18", encoder_weights="imagenet",
                              in_channels=1, classes=1, decoder_exact=False,
                              interp_output_size=True)

    # Add avgpooling
    model.encoder.layer4 = nn.Sequential(
        model.encoder.layer4,
        # nn.AdaptiveAvgPool3d((1, 1, 1))
    )
    activations = []

    def get_activations(self, input, output):
        for idx, features in enumerate(output):
            activations.append(features)
            print(f"encoder [{idx}] shape: ", features.shape)

    model.encoder.register_forward_hook(get_activations)

    def print_shape(self, input, output):
        for idx, features in enumerate(output):
            print(f"decoder [{idx}] shape: ", features.shape)

    for idx, block in enumerate(model.decoder.blocks):
        block.register_forward_hook(print_shape)

    x = torch.randn((1, 1, 121, 145, 121))
    with torch.no_grad():
        print(model(x).shape)
        feats = model.encoder(x)
        print("feats shape: ", feats[-1].shape)
