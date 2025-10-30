"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 16/05/24
"""
import argparse
import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scripts.commons import get_path_folder_by_name
from glob import glob
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def main():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--weights', type=str, help='path to root folder of model weights', required=True)
    parser.add_argument('--method', type=str, help='method to plot', default="all")
    parser.add_argument('--output', type=str, help='output folder', default="../figures")
    args = parser.parse_args()

    fig = plt.figure()

    root_folder = os.path.join(args.weights, get_path_folder_by_name(args.method))
    print(root_folder)

    for idx, pred_folder in enumerate(sorted(glob(root_folder))[:1]):
        print(f"pred_folder: {pred_folder}")

        print("Loading train_z.pt")
        train_feats = (torch.load(os.path.join(
            pred_folder, "train_z.pt"
        ), map_location="cpu"))
        train_feats = train_feats.view(train_feats.size(0), -1).numpy()
        train_df = pd.read_csv(os.path.join(
            pred_folder, "train_pred.csv"
        ))

        print("Loading test_z.pt")
        test_feats = torch.load(os.path.join(
            pred_folder, "test_z.pt"
        ), map_location="cpu")
        test_feats = test_feats.view(test_feats.size(0), -1).numpy()
        test_df = pd.read_csv(os.path.join(
            pred_folder, "test_pred.csv"
        ))
        print("test_df", test_df.shape)

        print("Fitting PCA")
        pca = PCA(n_components=2)
        pca.fit(train_feats)
        # pca.fit(test_feats)
        test_pca = pca.transform(test_feats)

        # tsne = TSNE(n_components=2, perplexity=30, n_iter=300)
        # test_pca = tsne.fit_transform(test_feats)

        plt.scatter(test_pca[:, 0], test_pca[:, 1],
                    c=test_df.age.values,
                    cmap="viridis",
                    s=1, alpha=1)

        # connect points of the same patient
        colors = {
            0: 'blue',
            1: 'green',
            2: 'red',
            3: 'black'
        }
        for p in test_df.participant_id_int.unique():
            idx = test_df.participant_id_int == p
            sort_idx = np.argsort(test_df.age[idx].values)
            plt.plot(test_pca[idx, 0][sort_idx], test_pca[idx, 1][sort_idx], alpha=0.25, linewidth=0.5,
                     c=colors[test_df.diagnosis_label[idx].values[0]])

    # Baseline AE
    plt.xlim(-50, 500)
    plt.ylim(-100, 100)

    # Info AE / LNE
    # plt.xlim(-150, 200)
    # plt.ylim(-200, 400)

    # k-AE
    # plt.xlim(-20, 100)
    # plt.ylim(-25, 25)


    # k-Consistency
    # none

    # Consistency
    # plt.xlim(-15, 15)
    # plt.ylim(-0.03, 0.03)

    # No Consistency
    # plt.xlim(-25, 25)
    # plt.ylim(-100, 100)

    plt.savefig(os.path.join(args.output, f"{args.method}_pca.png"), dpi=300)
    # plt.show()


if __name__ == '__main__':
    main()
