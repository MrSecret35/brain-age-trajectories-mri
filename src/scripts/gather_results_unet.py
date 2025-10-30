"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 30/04/24
"""
import argparse
import pandas as pd
import numpy as np
import models


def main():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
                                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--pred_folder', type=str, nargs='+', help='path to prediction folders', required=True)
    args = parser.parse_args()

    train_maes = []
    val_maes = []
    test_maes = []
    test_maes_corrected = []

    for idx, pred_folder in enumerate(sorted(args.pred_folder)):
        print(f"pred_folder: {pred_folder}")
        train_df = pd.read_csv(f"{pred_folder}/train_pred.csv")
        train_df = train_df[train_df.diagnosis == "control"]

        val_df = pd.read_csv(f"{pred_folder}/val_pred.csv")
        val_df = val_df[val_df.diagnosis == "control"]

        test_df = pd.read_csv(f"{pred_folder}/test_pred.csv")
        test_df = test_df[test_df.diagnosis == "control"]

        x_train, y_train = train_df.z_norm.values, train_df.age.values
        x_val, y_val = val_df.z_norm.values, val_df.age.values
        x_test, y_test = test_df.z_norm.values, test_df.age.values

        age_estimator = models.AgeEstimator()
        train_mae = age_estimator.fit(x_train.reshape(-1, 1), y_train)
        val_mae = age_estimator.score(x_val.reshape(-1, 1), y_val)
        test_mae = age_estimator.score(x_test.reshape(-1, 1), y_test)

        age_estimator_corrected = models.AgeEstimatorAdjustedCole(age_estimator)
        age_estimator_corrected.fit(x_val.reshape(-1, 1), y_val)
        test_mae_corrected = age_estimator_corrected.score(x_test.reshape(-1, 1), y_test)

        train_maes.append(train_mae)
        val_maes.append(val_mae)
        test_maes.append(test_mae)
        test_maes_corrected.append(test_mae_corrected)

        print(f"train_mae: {train_mae}")
        print(f"val_mae: {val_mae}")
        print(f"test_mae: {test_mae}")
        print(f"test_mae_corrected: {test_mae_corrected}")
        print()

    print(f"Train MAE: {np.mean(train_maes):.2f}±{np.std(train_maes):.2f}")
    print(f"Val MAE: {np.mean(val_maes):.2f}±{np.std(val_maes):.2f}")
    print(f"Test MAE: {np.mean(test_maes):.2f}±{np.std(test_maes):.2f}")
    print(f"Test MAE corrected: {np.mean(test_maes_corrected):.2f}±{np.std(test_maes_corrected):.2f}")


if __name__ == '__main__':
    main()
