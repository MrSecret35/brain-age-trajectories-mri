"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 24/03/24
"""

from typing import List, Union

import torch
import numpy as np
import pandas as pd
import os

from data.transforms import Pad
from .base import PackedCat12VBMDataset


class ADNI(PackedCat12VBMDataset):
    __dataset_id__ = 1

    def __init__(self, root, transform=None, target: Union[str, List[str]] = "all",
                 drop_duplicates=False, subset=['participant_id', 'Acq Date'],
                 fold=None, train=None, val=None, n_splits=5, map_labels=None, keep_repeat=False,
                 pad_to_std_size=True, drop_delta=True, load_followup=False):
        self.target = target
        self.fold = fold
        self.train = train
        self.val = val
        self.n_splits = n_splits
        self.drop_duplicates = drop_duplicates
        self.subset = subset
        self.map_labels = map_labels
        self.keep_repeat = keep_repeat
        self.root = root
        self.drop_delta = drop_delta

        self.pad_to_std_size = pad_to_std_size
        self.pad = Pad((1, 121, 145, 121))

        self.X, self.df = self.read_data(root, drop_duplicates, subset, fold, train, val, n_splits)
        self.T = transform
        self.load_followup = load_followup

        print(f"ADNI - Read {len(self.df)} records")

    def read_data(self, root, drop_duplicates, subset, fold, train, val, n_splits):
        df = pd.read_csv(os.path.join(root, "adni-complete-t1mri-mwp1u-participants.csv"))
        df = df[df['diagnosis'] != 'missing']

        if not self.keep_repeat:
            # print("ADNI - dropping repeated scans")
            df = df[~df['Description'].str.lower().str.contains('repeat')]

        df['delta'] = np.abs(df['age'] - df['age_r'])
        if self.drop_delta:
            # print("ADNI - dropping delta > 0.5")
            df = df[df.delta <= 0.5]
        df['age_int'] = df['age'].values
        df['age'] = df['age_r'].values
        df = df.drop(columns=['age_r'])

        df['participant_id_int'] = df['participant_id'].astype('category').cat.codes
        df['site_code'] = 0  # df['site'].astype('category').cat.codes
        df['site_code'] = df.site_code.apply(lambda v: int(str((self.__dataset_id__*1000)) + str(v)))
        df['binned_age'] = np.digitize(df.age, np.linspace(0, 100, 20))
        df['diagnosis_label'] = df['diagnosis'].map(PackedCat12VBMDataset.diagnosis_label_map)
        data = np.load(os.path.join(root, "adni-complete-t1mri-mwp1u.npy"), mmap_mode="r")

        # print("ADNI - original shape [csv]:", df.shape)
        # print("ADNI - original shape [npy]:", data.shape)

        df = self.get_fold(df=df, fold=fold, n_splits=n_splits, train=train, val=val)

        if self.target != "all":
            # print("=> Loading targets:", self.target)
            df = df[df.diagnosis.isin(self.target)]

        if drop_duplicates:
            # print("=> Dropping duplicates")
            df = df.drop_duplicates(subset)

        # print("ADNI - y shape [tsv]:", df.shape)
        # print(df.groupby('diagnosis').size())

        return data, df

    def __len__(self):
        return len(self.df)

    def read_sample(self, entry):
        x = self.X[entry.data_index]
        y = entry

        # x = self.X[self.df.data_index.iloc[index]]
        # y = self.df.iloc[index]

        if self.pad_to_std_size:
            x = self.pad(x)

        if self.T is not None:
            x = self.T(x)

        diagnosis_label = y['diagnosis_label']
        if self.map_labels is not None:
            diagnosis_label = self.map_labels[diagnosis_label]
        return x, y.age, diagnosis_label, y['participant_id_int'], \
            y['site_code'], self.__dataset_id__

    def __stack_entries(self, entries):
        x = np.stack([entry[0] for entry in entries], axis=0)
        age = np.array([entry[1] for entry in entries])
        diagnosis = np.array([entry[2] for entry in entries])
        patient_id = np.array([entry[3] for entry in entries])
        site_code = np.array([entry[4] for entry in entries])
        dataset_id = np.array([entry[5] for entry in entries])

        return x, age, diagnosis, patient_id, site_code, dataset_id

    def __getitem__(self, index):
        base_entry = self.df.iloc[index]
        patient_id = self.df.iloc[index]['participant_id_int']
        base_sample = self.read_sample(base_entry)

        if not self.load_followup:
            return base_sample

        # Get another random sample from same patient
        sampled_index = self.df[self.df['participant_id_int'] == patient_id].sample(n=1).index[0]
        sampled_entry = self.df[self.df.index == sampled_index].iloc[0]
        assert sampled_entry.participant_id_int == base_entry.participant_id_int

        followup_sample = self.read_sample(sampled_entry)

        return self.__stack_entries([base_sample, followup_sample])

    def get_patients_ids(self):
        return self.df.participant_id_int.unique()

    def get_patients_num(self):
        return len(self.get_patients_ids())

    def get_patients_metadata(self, patient_id):
        patient_df = self.df[self.df.participant_id_int == patient_id]
        patient_df = patient_df.sort_values('age')
        return patient_df

    def get_patients_volumes(self, patient_id):
        patients_entries = self.get_patients_metadata(patient_id)
        entries = [self.read_sample(entry) for _, entry in patients_entries.iterrows()]
        image_ids = [entry['Image Data ID'] for _, entry in patients_entries.iterrows()]
        return self.__stack_entries(entries), image_ids


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from torchvision import transforms

    T_train = transforms.Compose([
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    # n_views = 2
    # T_train = NViewTransform(T_train, n_views)

    train_dataset = ADNI(
        root=os.path.join(os.path.expanduser("~"), "scratch/data/cat12vbm"),
        transform=T_train, target=["control"], drop_duplicates=True,
        subset=["participant_id", "Acq Date"], fold=0, train=True,
        n_splits=5, load_followup=True
    )

    dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=False)

    batch = next(iter(dataloader))
    images = batch[0]
    print(images.shape)

    plt.imshow(images[0, 0, 0, :, :, 47], cmap='gray')
    plt.show()


