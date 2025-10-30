import unittest
import torch
import losses
import torch_segmentation_3d as seg3d
from main_unet import do_forward


class TestLoss(unittest.TestCase):

    @torch.no_grad()
    def test_consistency_loss(self):
        norm_consistency_loss = losses.NormConsistencyLoss()
        comp_consistency_loss = losses.CompConsistencyLoss()

        features = torch.randn(10, 1000)
        age_labels = torch.randint(low=40, high=70, size=(10,)).float()
        patient_labels = torch.randint(low=1, high=6, size=(10,)).float()

        loss = norm_consistency_loss(
            features=features,
            age_labels=age_labels,
            patient_labels=patient_labels
        )

        self.assertGreater(loss.item(), 0, f"Loss expected > 0, got {loss}")

        loss = comp_consistency_loss(
            features=features,
            age_labels=age_labels,
            patient_labels=patient_labels
        )
        self.assertGreater(loss.item(), 0, f"Loss expected > 0, got {loss}")

        features = torch.cat([features, features*2], dim=0)
        age_labels = torch.cat([age_labels, age_labels*2], dim=0)
        patient_labels = torch.arange(0, 10).repeat(2).float()

        loss = norm_consistency_loss(
            features=features,
            age_labels=age_labels,
            patient_labels=patient_labels
        )
        self.assertTrue(torch.allclose(loss, torch.tensor(0.), atol=1e-6), f"Loss expected = 0, got {loss}")

        loss = comp_consistency_loss(
            features=features,
            age_labels=age_labels,
            patient_labels=patient_labels
        )
        self.assertTrue(torch.allclose(loss, torch.tensor(0.), atol=1e-6), f"Loss expected = 0, got {loss}")

    @torch.no_grad()
    def test_consistency_loss_fast(self):
        comp_consistency_loss = losses.CompConsistencyLossFast()

        features = torch.randn(10, 2, 1000)
        age_labels = torch.randint(low=40, high=70, size=(10, 1)).float()
        age_labels = torch.stack([age_labels[:, 0], 2 * age_labels[:, 0]], dim=1)
        loss = comp_consistency_loss(
            features=features,
            age_labels=age_labels
        )
        self.assertGreater(loss.item(), 0, f"Loss expected > 0, got {loss}")

        features = torch.stack([features[:, 0], 2 * features[:, 0]], dim=1)
        loss = comp_consistency_loss(
            features=features,
            age_labels=age_labels
        )
        self.assertTrue(torch.allclose(loss, torch.tensor(0.), atol=1e-6), f"Loss expected = 0, got {loss}")

    @torch.no_grad()
    def test_reconstruction_consistency_loss(self):
        model = seg3d.models.Unet(
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=1, classes=1,
            decoder_exact=False,
            interp_output_size=True
        )
        model.eval()

        bsz = 2
        x = torch.randn((bsz, 2, 1, 121, 145, 121))
        age_labels = torch.randint(low=40, high=70, size=(bsz, 1)).float()
        ratios = torch.randint(low=1, high=6, size=(bsz, )).float()
        age_labels = torch.stack([age_labels[:, 0], ratios * age_labels[:, 0]], dim=1)

        features, output = do_forward(model, x.view(bsz * 2, 1, 121, 145, 121))

        rec_consistency_loss = losses.ReconstructionConsistencyLoss()

        loss, _ = rec_consistency_loss(
           x=x, age_labels=age_labels,
           features=features,
           model=model
        )
        self.assertGreater(loss.item(), 0, f"Loss expected > 0, got {loss}")

        def ovverride_forward(mock_x):
            print("override forward")
            return x[:, 1]

        del model.segmentation_head
        model.segmentation_head = lambda mock: ovverride_forward(mock)
        # features, output = do_forward(model, x.view(bsz * 2, 1, 121, 145, 121))
        loss, scaled_features = rec_consistency_loss(
            x=x, age_labels=age_labels,
            features=features,
            model=model
        )
        self.assertTrue(loss < 1e-10, f"Loss expected = 0, got {loss}")

        # Check that bottleneck features have been rescaled properly
        bottleneck_features = features[-1][::2]  # target values (2nd followup)
        self.assertTrue(torch.allclose(bottleneck_features * ratios[:, None, None, None, None], scaled_features[-1]))


if __name__ == '__main__':
    unittest.main()


