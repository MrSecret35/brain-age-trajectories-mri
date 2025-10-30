"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 30/04/24
"""
import torch
import pandas as pd
import numpy as np
import os
from data import ADNI
from test_unet import get_transforms, parse_arguments, load_checkpoint
from helpers.inference import forward_scaled


def load_data(opts):
    _, T_test = get_transforms(opts)

    train_dataset = ADNI(
        opts.data_dir, transform=T_test, target="all", drop_duplicates=True,
        subset=["participant_id", "Acq Date"], fold=opts.fold,
        train=True, val=False, n_splits=opts.n_splits,
    )

    val_dataset = ADNI(
        opts.data_dir, transform=T_test, target="all", drop_duplicates=True,
        subset=["participant_id", "Acq Date"], fold=opts.fold,
        train=True, val=True, n_splits=opts.n_splits,
    )

    test_dataset = ADNI(
        opts.data_dir, transform=T_test, target="all", drop_duplicates=True,
        subset=["participant_id", "Acq Date"], fold=opts.fold,
        train=False, val=False, n_splits=opts.n_splits,
    )

    return train_dataset, val_dataset, test_dataset


@torch.no_grad()
def compute_trajectory_error(model, dataset: ADNI, opts):
    model.eval()

    reconstruction_err = []
    scale_factor = []
    delta = []
    age = []
    all_image_ids = []

    patient_ids = dataset.get_patients_ids()
    for idx, patient_id in enumerate(patient_ids):
        patient_data, image_ids = dataset.get_patients_volumes(patient_id)
        volumes, ages, diagnosis, patient_id, _, _ = patient_data
        volumes = torch.from_numpy(volumes).float().to(opts.device)

        num_exams = volumes.shape[0]

        for i in range(1):  # range(num_exams):
            base_scan = volumes[i]
            base_age = ages[i]
            base_recon = forward_scaled(model, base_scan.unsqueeze(0), 1.0)
            base_err = torch.nn.functional.l1_loss(base_recon, base_scan.unsqueeze(0))

            reconstruction_err.append(base_err.item())
            scale_factor.append(1.0)
            delta.append(0)
            age.append(base_age)
            all_image_ids.append(image_ids[0])

            for j in range(i+1, num_exams):
                age.append(ages[j])

                followup_scan = volumes[j]
                age_ratio = ages[j] / base_age
                scale_factor.append(age_ratio)
                delta.append(ages[j] - base_age)

                recon = forward_scaled(model, base_scan.unsqueeze(0), age_ratio)
                err = torch.nn.functional.l1_loss(recon, followup_scan.unsqueeze(0))
                reconstruction_err.append(err.item())

                all_image_ids.append(image_ids[j])

        print(f"Patient {idx+1}/{len(patient_ids)}")

    sort_idx = np.argsort(scale_factor)

    scale_factor = np.array(scale_factor)[sort_idx]
    reconstruction_err = np.array(reconstruction_err)[sort_idx]
    delta = np.array(delta)[sort_idx]
    age = np.array(age)[sort_idx]
    all_image_ids = np.array(all_image_ids)[sort_idx]

    return reconstruction_err, scale_factor, delta, age, all_image_ids


@torch.no_grad()
def main():
    print("******** Aging Trajectories MRI - BigMRI test unet ********")
    opts = parse_arguments()
    model, checkpoint_opts = load_checkpoint(opts)
    train_dataset, val_dataset, test_dataset = load_data(checkpoint_opts)

    # train_err, train_scale, train_age = compute_trajectory_error(model, train_dataset, opts)
    # val_err, val_scale, val_age = compute_trajectory_error(model, val_dataset, opts)
    test_err, test_scale, test_delta, test_age, test_ids = compute_trajectory_error(model, test_dataset, opts)

    # train_df = pd.DataFrame({"reconstruction_err": train_err, "scale_factor": train_scale, "age": train_age})
    # val_df = pd.DataFrame({"reconstruction_err": val_err, "scale_factor": val_scale, "age": val_age})
    test_df = pd.DataFrame({"reconstruction_err": test_err, "scale_factor": test_scale, "delta": test_delta,
                            "age": test_age, "Image Data ID": test_ids})

    # train_df.to_csv("train_reconstruction_err.csv", index=False)
    # val_df.to_csv("val_reconstruction_err.csv", index=False)
    len1 = len(test_dataset.df)
    len2 = len(test_df)
    test_df = test_dataset.df.merge(test_df, how="inner", on="Image Data ID")
    test_df.to_csv(os.path.join(
        os.path.dirname(opts.weights),
        "test_reconstruction_err.csv"
    ), index=False)
    assert len(test_df) == len1, f"{len(test_df)} != {len1} ({len2})"


if __name__ == '__main__':
    main()
