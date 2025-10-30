"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 06/05/24
"""

import argparse
import numpy as np
import models
import matplotlib.pyplot as plt
import os

from sklearn.metrics import roc_curve, roc_auc_score
from scripts.commons import get_path_folder_by_name, read_prediction_df
from glob import glob


def main():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--pred_folder', type=str, help='path to prediction folders (root)', required=True)
    parser.add_argument('--method', type=str, help='method to plot', default="Consistency")
    args = parser.parse_args()

    with plt.style.context('bmh'):
        for diagnosis in [["control", "AD"], ["control", "sMCI"], ["sMCI", "pMCI"], ["pMCI", "AD"]]:
            fold_bag_curve = []
            fold_bag_auc = []

            fold_rec_err_curve = []
            fold_rec_err_auc = []

            plt.figure()
            plt.title(f"{diagnosis[0]} vs {diagnosis[1]} ({args.method})", fontsize=16)
            base_fpr = np.linspace(0, 1, 101)

            root_folder = os.path.join(args.pred_folder, get_path_folder_by_name(args.method))

            for idx, pred_folder in enumerate(sorted(glob(root_folder))):
                print(f"pred_folder: {pred_folder}")

                # Bag-based
                train_df = read_prediction_df(f"{pred_folder}/train_pred.csv", "control")
                val_df = read_prediction_df(f"{pred_folder}/val_pred.csv", "control")
                test_df = read_prediction_df(f"{pred_folder}/test_pred.csv", diagnosis)
                test_df['label'] = test_df.diagnosis.map({diagnosis[0]: 0, diagnosis[1]: 1})

                x_train, y_train = train_df.z_norm.values, train_df.age.values
                x_val, y_val = val_df.z_norm.values, val_df.age.values
                x_test, y_test = test_df.z_norm.values, test_df.age.values

                age_estimator = models.AgeEstimator()
                age_estimator.fit(x_train.reshape(-1, 1), y_train)
                age_estimator = models.AgeEstimatorAdjustedCole(age_estimator, False)
                age_estimator.fit(x_val.reshape(-1, 1), y_val)
                y_test_pred = age_estimator.predict(x_test.reshape(-1, 1))

                bag = y_test_pred - y_test
                auc = roc_auc_score(test_df.label.values, bag)
                fpr, tpr, _ = roc_curve(test_df.label.values, bag)

                plt.plot(fpr, tpr, 'b', alpha=0.15)
                tpr = np.interp(base_fpr, fpr, tpr)
                tpr[0] = 0.0
                fold_bag_curve.append(tpr)
                fold_bag_auc.append(auc)

                # Reconstruction error based
                test_rec_df = read_prediction_df(f"{pred_folder}/test_reconstruction_err.csv", diagnosis)
                test_rec_df['label'] = test_rec_df.diagnosis.map({diagnosis[0]: 0, diagnosis[1]: 1})
                rec_err = test_rec_df.reconstruction_err.values

                auc = roc_auc_score(test_rec_df.label.values, rec_err)
                fpr, tpr, _ = roc_curve(test_rec_df.label.values, rec_err)

                plt.plot(fpr, tpr, 'r', alpha=0.15)
                tpr = np.interp(base_fpr, fpr, tpr)
                tpr[0] = 0.0
                fold_rec_err_curve.append(tpr)
                fold_rec_err_auc.append(auc)

            fold_bag_curve = np.array(fold_bag_curve)
            mean_bag_curve = fold_bag_curve.mean(axis=0)
            std_bag_curve = fold_bag_curve.std(axis=0)
            plt.plot(base_fpr, mean_bag_curve, 'b', label=f'Bag-based (AUC: {np.mean(fold_bag_auc):.2f})')
            plt.fill_between(base_fpr, mean_bag_curve - std_bag_curve, mean_bag_curve + std_bag_curve, color='b', alpha=0.2)

            fold_rec_err_curve = np.array(fold_rec_err_curve)
            mean_rec_err_curve = fold_rec_err_curve.mean(axis=0)
            std_rec_err_curve = fold_rec_err_curve.std(axis=0)
            plt.plot(base_fpr, mean_rec_err_curve, 'r', label=f'Reconstruction error-based (AUC: {np.mean(fold_rec_err_auc):.2f})')
            plt.fill_between(base_fpr, mean_rec_err_curve - std_rec_err_curve, mean_rec_err_curve + std_rec_err_curve, color='r', alpha=0.2)

            plt.legend(fontsize=12)
            plt.xlabel('False Positive Rate', fontsize=14)
            plt.ylabel('True Positive Rate', fontsize=14)

            plt.plot([0, 1], [0, 1], 'k--')

            plt.savefig(f"../figures/{args.method}_{diagnosis[0]}_vs_{diagnosis[1]}_roc.pdf", dpi=200, bbox_inches='tight', pad_inches=0.1)
            # plt.show()


if __name__ == '__main__':
    main()
