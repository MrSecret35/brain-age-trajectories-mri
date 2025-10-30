"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 02/05/24
"""
import argparse
import os
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import pandas as pd
import numpy as np
import scripts.commons as commons
from glob import glob


def read_cv_df(path, poly_degree=2):
    fold_df = []
    pols = []

    for fold_path in glob(path):
        df = pd.read_csv(fold_path)
        df = df[df.diagnosis == "control"]
        print(df.head())
        fold_df.append(df)

        pol = np.polyfit(df.scale_factor, df.reconstruction_err, poly_degree)
        pols.append(pol)

    avg_pol = [np.mean([p[i] for p in pols]) for i in range(poly_degree+1)]
    return avg_pol, pd.concat(fold_df)


def main():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
                                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--weights', type=str, help='path to root folder of model weights', required=True)
    parser.add_argument('--method', type=str, help='method to plot', default="all")
    parser.add_argument('--output', type=str, help='output folder', default="../figures")
    args = parser.parse_args()

    with plt.style.context('bmh'):
        fig = plt.figure()
        ax = fig.add_subplot(111)

        for name, (l1, l2, l3, l4, l5) in commons.confs:
            if args.method != "all" and name != args.method:
                continue

            root_folder = (f"1_unet_resnet18_adam_tf_none_lambdas{l1}_{l2}_{l3}_{l4}_{l5}_"
                           f"temp0.1_eps0.0_views1_k1_lr0.0001_step_step100_rate0.1_"
                           f"wd5e-05_bsz10_trainall_False_fold*_splits5_trial0")

            trend, df = read_cv_df(os.path.join(args.weights, root_folder, "test_reconstruction_err.csv"),
                                   poly_degree=1)

            # Map df.patient_id to unique progressive array
            #df['patient_id'] = pd.Categorical(df['patient_id'])
            # df['patient_id'] = df['patient_id'].cat.codes

            #color_shades = cmaps[name](np.linspace(0, 1, len(df.participant_id_int.unique())))
            #colors = [color_shades[p] for p in df.participant_id_int]
            # plt.scatter(df.scale_factor, df.reconstruction_err, c=colors, alpha=0.25, s=2)
            # sns.regplot(
            #     x='scale_factor', y='reconstruction_err', data=df,
            #     color=cmaps[name](0.5), ax=ax,
            #     order=3,
            #     label=name,
            #     marker="x",
            #     scatter_kws={"alpha": 0.25, "s": 2}
            # )

            xx = np.linspace(df.scale_factor.min(), df.scale_factor.max(), 100)
            yy = np.polyval(trend, xx)
            ax.plot(xx, yy, label=name,
                    c=commons.cmaps[name](0.5),
                    linewidth=2,
                    linestyle='--',
                    path_effects=[pe.Stroke(linewidth=3, foreground='black'), pe.Normal()]
            )

        ax.legend()
        ax.set_xlabel("Age (norm) scale factor", fontsize=14)
        ax.set_ylabel("Reconstruction Error", fontsize=14)
        # plt.ylim(0, 0.01)
        # plt.yscale('log')
        plt.savefig(f"{args.output}/healthy_trajectories_error.pdf", dpi=200, bbox_inches='tight', pad_inches=0.1)
        plt.show()


if __name__ == '__main__':
    main()
