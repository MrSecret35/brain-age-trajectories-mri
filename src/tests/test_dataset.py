"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 08/04/24
"""
import unittest

import numpy as np
import torch
import torch.utils.data
import os
from torchvision import transforms
from data import ADNI
from util import NViewTransform


class TestADNI(unittest.TestCase):
    def __make_dataset(self, followup):
        T_train = transforms.Compose([
            transforms.Lambda(lambda x: torch.from_numpy(x).float()),
            transforms.Normalize(mean=0.0, std=1.0)
        ])

        dataset = ADNI(
            root=os.path.join(os.path.expanduser("~"), "scratch/data/cat12vbm"),
            transform=T_train, target="all", drop_duplicates=True,
            subset=["participant_id", "Acq Date"], fold=0, train=False,
            n_splits=5, load_followup=followup
        )

        return dataset

    def test_dataset_len(self):
        train_followup = self.__make_dataset(followup=True)
        train_nofollowup = self.__make_dataset(followup=False)

        self.assertEqual(len(train_followup), len(train_nofollowup))

    def test_patient_loading(self):
        dataset = self.__make_dataset(False)

        self.assertEqual(dataset.get_patients_num(), len(dataset.df.participant_id.unique()))

        patients_id = dataset.get_patients_ids()
        for patient_id in patients_id:
            self.assertEqual(len(dataset.get_patients_metadata(patient_id)),
                             len(dataset.df[dataset.df.participant_id_int == patient_id]))

        # random_idx = torch.randint(0, dataset.get_patients_num(), (1,)).item()
        patient_id = 1702  # patients_id[random_idx]
        patient_data, image_ids = dataset.get_patients_volumes(patient_id)
        patient_volumes = torch.tensor(patient_data[0])
        print(patient_volumes.shape)
        self.assertEqual(len(image_ids), patient_volumes.shape[0])
        self.assertEqual(patient_volumes.shape, (len(dataset.get_patients_metadata(patient_id)), 1, 121, 145, 121))

        patient_age = patient_data[1]
        df_age = dataset.df[dataset.df.participant_id_int == patient_id].age.values
        print(np.sort(patient_age), np.sort(df_age))
        self.assertTrue(np.array_equal(np.sort(patient_age), np.sort(df_age)))


    @torch.no_grad()
    def test_shape(self):
        train_dataset = self.__make_dataset(followup=True)
        dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=False)
        batch = next(iter(dataloader))

        print("x.shape:", batch[0].shape)  # (batch_size, n_followups, 1, 121, 145, 121)
        print("age.shape:", batch[1].shape)
        print("diagnosis.shape:", batch[2].shape)
        print("participant_id.shape:", batch[3].shape)
        print("site_code.shape:", batch[4].shape)
        print("dataset_id.shape:", batch[5].shape)

        self.assertEqual(batch[0].shape, (8, 2, 1, 121, 145, 121))
        self.assertEqual(batch[1].shape, (8, 2))
        self.assertEqual(batch[2].shape, (8, 2))
        self.assertEqual(batch[3].shape, (8, 2))
        self.assertEqual(batch[4].shape, (8, 2))
        self.assertEqual(batch[5].shape, (8, 2))

        images = batch[0]
        images = images.view(-1, 1, 121, 145, 121)

        self.assertEqual(images.shape[0], 8 * 2)
        self.assertEqual(images.shape[1], 1)
        print("images.shape:", images.shape)

        orig = images.view(8, 2, 1, 121, 145, 121)
        self.assertTrue(torch.equal(orig, batch[0]))


if __name__ == '__main__':
    unittest.main()
