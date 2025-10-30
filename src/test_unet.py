"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 26/04/24
"""

import argparse
import os

import torch
import torch.utils.data
import torch.utils.tensorboard

from main_infonce import get_transforms
from main_unet import load_model
from util import set_seed
from data import ADNI


def parse_arguments():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Misc
    parser.add_argument('--prefix', type=str, help='run prefix', default='')
    parser.add_argument('--device', type=str, help='torch device', default='cuda')

    # Data
    parser.add_argument('--data_dir', type=str, help='path of data dir', default='/data')

    # Model
    parser.add_argument('--weights', type=str, help='path to model weights', required=True)

    opts = parser.parse_args()

    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available, using CPU")
        opts.device = "cpu"

    return opts


def load_data(opts, load_followup=False, shuffle_train=False):
    _, T_test = get_transforms(opts)

    train_dataset = ADNI(
        opts.data_dir, transform=T_test, target="all", drop_duplicates=True,
        subset=["participant_id", "Acq Date"], fold=opts.fold,
        train=True, val=False, n_splits=opts.n_splits,
        load_followup=load_followup
    )

    val_dataset = ADNI(
        opts.data_dir, transform=T_test, target="all", drop_duplicates=True,
        subset=["participant_id", "Acq Date"], fold=opts.fold,
        train=True, val=True, n_splits=opts.n_splits,
        load_followup=load_followup
    )

    test_dataset = ADNI(
        opts.data_dir, transform=T_test, target="all", drop_duplicates=True,
        subset=["participant_id", "Acq Date"], fold=opts.fold,
        train=False, val=False, n_splits=opts.n_splits,
        load_followup=load_followup
    )

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opts.batch_size,
                                               shuffle=shuffle_train, num_workers=8, persistent_workers=False)

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=opts.batch_size,
                                             shuffle=False, num_workers=8, persistent_workers=False)

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=opts.batch_size,
                                              shuffle=False, num_workers=8, persistent_workers=False)

    return train_loader, val_loader, test_loader


def load_checkpoint(opts):
    print("=> Loading checkpoint")
    checkpoint = torch.load(opts.weights, map_location=opts.device)
    checkpoint_opts = checkpoint['opts']
    checkpoint_opts.data_dir = opts.data_dir
    if not hasattr(checkpoint_opts, 'bottleneck'):
        checkpoint_opts.bottleneck = False
    set_seed(checkpoint_opts.trial)

    model, _ = load_model(checkpoint_opts)
    model.load_state_dict(checkpoint['model'])
    model = model.to(opts.device)
    model.eval()

    return model, checkpoint_opts


@torch.no_grad()
def main():
    print("******** Aging Trajectories MRI - BigMRI test unet ********")
    opts = parse_arguments()
    model, checkpoint_opts = load_checkpoint(opts)
    train_loader, val_loader, test_loader = load_data(checkpoint_opts, load_followup=False, shuffle_train=False)

    def get_norms(dataloader):
        all_z = []
        all_norms = []
        for idx, (images, _, _, _, _, _) in enumerate(dataloader):
            images = images.to(opts.device)
            bsz = images.size(0)

            features = model.encoder(images)
            z = features[-1] #.view(bsz, -1)
            print("z.shape:", z.shape)

            all_z.append(z)
            all_norms.append(torch.norm(z.view(bsz, -1), p=2, dim=1).to("cpu", non_blocking=True))

        return torch.cat(all_norms, dim=0), torch.cat(all_z, dim=0)

    print("=> Computing norms on training set")
    train_norms, train_z = get_norms(train_loader)
    train_loader.dataset.df['z_norm'] = train_norms.numpy()
    train_loader.dataset.df.to_csv(os.path.join(
        os.path.dirname(opts.weights), "train_pred.csv"
    ), index=False)
    torch.save(train_z, os.path.join(
        os.path.dirname(opts.weights), "train_z.pt"
    ))
    print("train_z.shape", train_z.shape)

    print("=> Computing norms on validation set")
    val_norms, val_z = get_norms(val_loader)
    val_loader.dataset.df['z_norm'] = val_norms.numpy()
    val_loader.dataset.df.to_csv(os.path.join(
        os.path.dirname(opts.weights), "val_pred.csv"
    ), index=False)
    torch.save(val_z, os.path.join(
        os.path.dirname(opts.weights), "val_z.pt"
    ))

    print("=> Computing norms on test set")
    test_norms, test_z = get_norms(test_loader)
    test_loader.dataset.df['z_norm'] = test_norms.numpy()
    test_loader.dataset.df.to_csv(os.path.join(
        os.path.dirname(opts.weights), "test_pred.csv"
    ), index=False)
    torch.save(test_z, os.path.join(
        os.path.dirname(opts.weights), "test_z.pt"
    ))


if __name__ == '__main__':
    main()
