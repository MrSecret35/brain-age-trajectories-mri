"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 24/03/24
"""


import pandas as pd
import numpy as np
import torch.utils.data
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import KBinsDiscretizer
from typing import Union


class PackedCat12VBMDataset(torch.utils.data.Dataset):
    diagnosis_label_map = {
        'control': 0,
        'AD': 1,
        'MCI': 2,
        'pMCI': 3,
        'sMCI': 4
    }

    def get_fold(self, df: pd.DataFrame, fold: int, n_splits: int, train: bool, val: Union[None, bool]):
        if fold is None:
            return df

        if train is None:
            raise ValueError("train must be true or false if fold != None")

        if not train and val:
            raise ValueError("val must be false if train is false")

        # Compute optimal number of bins for age
        print("=> Computing optimal number of bins for age")
        _, bin_edges = np.histogram(df.age, bins='auto')
        age_discretized = KBinsDiscretizer(
            n_bins=len(bin_edges) - 1, encode='ordinal'
        ).fit_transform(df.age.values.reshape(-1, 1))
        df["age_discretized"] = age_discretized

        print(f"=> Doing CV (k={n_splits} fold={fold})")

        kfold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        folds = list(kfold.split(df, y=age_discretized, groups=df.participant_id))
        train_idx, test_idx = folds[fold]

        if train:
            print("=> Selecting train_idx")
            df = df.iloc[train_idx]
        else:
            print("=> Selecting test_idx")
            df = df.iloc[test_idx]

        if train and val is not None:
            print("=> Splitting into 70% train and 30% validation")

            val_kfold = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
            val_folds = val_kfold.split(
                df, y=df.age_discretized,
                groups=df.participant_id_int
            )
            train_idx, val_idx = next(val_folds)
            print(f"=> Selecting val={val}")
            df = df.iloc[val_idx] if val else df.iloc[train_idx]

        print("=> Got", df.shape, "samples")
        return df
