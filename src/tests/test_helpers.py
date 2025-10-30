"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 30/04/24
"""
import unittest
import torch
import torch_segmentation_3d as seg3d
from helpers.inference import forward_scaled


class TestHelpers(unittest.TestCase):

    @torch.no_grad()
    def test_scaled_forward(self):
        model = seg3d.models.Unet(
            encoder_name="resnet18",
            encoder_weights="imagenet",
            in_channels=1, classes=1,
            decoder_exact=False,
            interp_output_size=True
        )

        x = torch.randn((1, 1, 51, 45, 51))
        scale_factor = 2.3

        output = forward_scaled(model, x, scale_factor)
        self.assertEqual(output.shape, x.shape)
