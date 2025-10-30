"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 03/05/24
"""
import matplotlib.pyplot as plt
import pandas as pd
from data.base import PackedCat12VBMDataset


confs = [
    ("Baseline AE", [1.0, 0.0, 0.0, 0.0, 0.0]),
    ("Info AE", [1.0, 1.0, 0.0, 0.0, 0.0]),
    ("k-AE", [1.0, 0.0, 1.0, 0.0, 0.0]),
    ("k-Enc. Consistency", [1.0, 1.0, 1.0, 1.0, 0.0]),
    ("k-Consistency", [1.0, 1.0, 1.0, 1.0, 1.0]),
    ("Enc. Consistency", [1.0, 1.0, 0.0, 1.0, 0.0]),
    ("Consistency", [1.0, 1.0, 0.0, 1.0, 1.0]),
    ("No Consistency", [1.0, 1.0, 1.0, 0.0, 0.0]),
]

cmaps = {
    'Baseline AE': plt.cm.Reds,
    'Info AE': plt.cm.PuBu,
    'k-AE': plt.cm.Purples,
    'k-Enc. Consistency': plt.cm.Blues,
    'k-Consistency': plt.cm.Greens,
    'Enc. Consistency': plt.cm.Oranges,
    'Consistency': plt.cm.Greys,
    'No Consistency': plt.cm.Purples,
}


def get_conf_by_name(name):
    for conf_name, conf in confs:
        if conf_name == name:
            return conf
    raise ValueError(f"Conf not found: {name}")

def get_path_folder_by_name(name):
    l1, l2, l3, l4, l5 = get_conf_by_name(name)
    root_folder = (f"1_unet_resnet18_adam_tf_none_lambdas{l1}_{l2}_{l3}_{l4}_{l5}_"
                   f"temp0.1_eps0.0_views1_k1_lr0.0001_step_step100_rate0.1_"
                   f"wd5e-05_bsz10_trainall_False_fold*_splits5_trial0")
    return root_folder


def read_prediction_df(path, diagnosis: str | list[str] = "all", baseline_only=False):
    df = pd.read_csv(path)

    df.loc[(df["diagnosis"] == "AD") & (df["pMCI"] == 1), "diagnosis"] = "pMCI"
    df.loc[df["diagnosis"] == "MCI", "diagnosis"] = "sMCI"
    df['diagnosis_label'] = df['diagnosis'].map(PackedCat12VBMDataset.diagnosis_label_map)

    if "age_x" in df.columns:
        df['age'] = df['age_x']

    if diagnosis != "all":
        if isinstance(diagnosis, list):
            df = df[df.diagnosis.isin(diagnosis)]
        elif isinstance(diagnosis, str):
            df = df[df.diagnosis == diagnosis]
        else:
            raise ValueError(f"diagnosis must be either a string or a list of strings")

    if baseline_only:
        # Groupby participant_id and select entry with minimum age
        df = df.loc[df.groupby('participant_id')['age'].idxmin()]

    return df
