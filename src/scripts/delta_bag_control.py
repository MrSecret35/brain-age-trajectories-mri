"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 30/04/24
"""
import argparse
import pandas as pd
import numpy as np
import models
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--pred_folder', type=str, nargs='+', help='path to prediction folders', required=True)
    args = parser.parse_args()

    train_maes = []
    val_maes = []
    test_maes = []

    all_x = []
    all_y = []
    fold_fit = []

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

        age_estimator = models.AgeEstimatorAdjustedCole(age_estimator)
        # age_estimator.fit(x_val.reshape(-1, 1), y_val)

        y_pred_test = age_estimator.predict(x_test.reshape(-1, 1))
        fold_fit.append(np.polyfit(test_df.age.values, y_pred_test, 1))
        all_x.extend(test_df.age.values)
        all_y.extend(y_pred_test)

        val_mae = age_estimator.score(x_val.reshape(-1, 1), y_val)
        test_mae = age_estimator.score(x_test.reshape(-1, 1), y_test)
        train_maes.append(train_mae)
        val_maes.append(val_mae)
        test_maes.append(test_mae)

        print(f"train_mae: {train_mae}")
        print(f"val_mae: {val_mae}")
        print(f"test_mae: {test_mae}")
        print()

    print(f"Train MAE: {np.mean(train_maes):.2f}±{np.std(train_maes):.2f}")
    print(f"Val MAE: {np.mean(val_maes):.2f}±{np.std(val_maes):.2f}")
    print(f"Test MAE: {np.mean(test_maes):.2f}±{np.std(test_maes):.2f}")

    all_x = np.array(all_x)
    all_y = np.array(all_y)

    plt.figure()
    plt.scatter(all_x, all_y - all_x, alpha=0.5)
    pol = np.mean(fold_fit, axis=0)
    x = np.linspace(50, 100, 100)
    y = np.poly1d(pol)(x) - x
    plt.plot(x, y, color='red')
    plt.ylim(-50, 50)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
    plt.show()


if __name__ == '__main__':
    main()
