"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 30/04/24
"""
import torch
import torch_segmentation_3d as seg3d


def forward_scaled(model: seg3d.models.Unet, x, scale_factor):
    features = model.encoder(x)
    features[-1] = features[-1] * scale_factor
    decoder_output = model.decoder(*features)
    output = model.segmentation_head(decoder_output)
    if model.interp_output_size:
        output = torch.nn.functional.interpolate(output, size=x.shape[2:], mode="trilinear")
    return output
