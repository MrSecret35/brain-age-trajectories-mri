"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 18/05/24
"""

import argparse
import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from scripts.commons import get_path_folder_by_name, read_prediction_df
from glob import glob
from models.estimators import DiagnosisEstimator
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--weights', type=str, help='path to root folder of model weights', required=True)
    parser.add_argument('--method', type=str, help='pretrain method', default="all")
    parser.add_argument('--max_iter', type=int, default=10000)
    args = parser.parse_args()

    root_folder = os.path.join(args.weights, get_path_folder_by_name(args.method))
    print(root_folder)

    results = defaultdict(list)

    pooling = torch.nn.AdaptiveAvgPool3d((2, 2, 2))

    for idx, pred_folder in enumerate(sorted(glob(root_folder))[:1]):
        print(f"pred_folder: {pred_folder}")

        print("Loading train_z.pt")
        train_feats = torch.load(os.path.join(
            pred_folder, "train_z.pt"
        ), map_location="cpu")
        print("train_feats", train_feats.shape)
        train_feats = pooling(train_feats).view(train_feats.size(0), -1).numpy()
        print("train_feats", train_feats.shape)

        train_df = read_prediction_df(os.path.join(
            pred_folder, "train_pred.csv"
        ))

        print("Loading test_z.pt")
        test_feats = torch.load(os.path.join(
            pred_folder, "test_z.pt"
        ), map_location="cpu")
        test_feats = pooling(test_feats).view(test_feats.size(0), -1).numpy()
        print("test_feats", test_feats.shape)

        test_df = read_prediction_df(os.path.join(
            pred_folder, "test_pred.csv"
        ))
        print("test_df", test_df.shape)

        for targets in [["control", "AD"], ["sMCI", "pMCI"]]:
            idx = (train_df.diagnosis.isin(targets))
            train_feats_ = train_feats[idx]
            train_df_ = train_df[idx].copy()
            train_df_['diagnosis_label'] = train_df_.diagnosis.map({d: i for i, d in enumerate(targets)})

            idx = (test_df.diagnosis.isin(targets))
            test_feats_ = test_feats[idx]
            test_df_ = test_df[idx].copy()
            test_df_['diagnosis_label'] = test_df_.diagnosis.map({d: i for i, d in enumerate(targets)})

            print("Fitting estimator", targets)
            clf = DiagnosisEstimator(max_iter=args.max_iter)
            clf.fit(train_feats_, train_df_.diagnosis_label.values)
            test_bacc = clf.score(test_feats_, test_df_.diagnosis_label.values)

            print("Fold", idx, "targets", targets, "bacc: ", test_bacc)
            test_df_['pred'] = clf.predict(test_feats_)
            test_df_['diagnosis_label_mapped'] = test_df_.diagnosis.map({i: d for i, d in enumerate(targets)})
            test_df_.to_csv(os.path.join(pred_folder, f"test_pred_{targets[0]}_{targets[1]}.csv"), index=False)

            results["-".join(targets)].append(test_bacc)

    for k, v in results.items():
        print(f"{k}: {np.mean(v)}\std{{{np.std(v)}}}")


if __name__ == '__main__':
    main()
