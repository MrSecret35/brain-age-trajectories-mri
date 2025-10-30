"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 25/03/24
"""

import argparse
import datetime
import math
import os
import shutil
import time

import torch
import torch.utils.data
import torch.utils.tensorboard
import torch.nn.functional as F
import wandb
from torch import nn
from torchvision import transforms

import losses
import models
from data.adni import ADNI
from data import BigMRIDataset
from data.transforms import Crop, Pad, Cutout
from util import AverageMeter, MAE, NViewTransform, ensure_dir, set_seed, arg2bool, save_model
from util import warmup_learning_rate, adjust_learning_rate


def parse_arguments():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Misc
    parser.add_argument('--prefix', type=str, help='run prefix', default='')
    parser.add_argument('--device', type=str, help='torch device', default='cuda')
    parser.add_argument('--print_freq', type=int, help='print frequency', default=10)
    parser.add_argument('--test_freq', type=int, help='test frequency', default=50)
    parser.add_argument('--trial', type=int, help='random seed / trial id', default=0)
    parser.add_argument('--save_dir', type=str, help='output dir', default='output')
    parser.add_argument('--amp', type=arg2bool, help='use amp', default=False)
    parser.add_argument('--clip_grad', type=arg2bool, help='clip gradient to prevent nan', default=False)
    parser.add_argument('--restore', action='store_true',
                        help='restore training (only if trained epochs < opts.epochs)', default=False)

    # Data
    parser.add_argument('--data_dir', type=str, help='path of data dir', default='/data')

    # Model
    parser.add_argument('--model', type=str, help='model architecture', default='resnet18')

    # Optimizer
    parser.add_argument('--epochs', type=int, help='number of epochs', default=300)
    parser.add_argument('--batch_size', type=int, help='batch size', default=256)
    parser.add_argument('--warm', type=arg2bool, help='warmup lr', default=False)

    parser.add_argument('--optimizer', type=str, help="optimizer (adam or sgd)",
                        choices=["adam", "sgd"], default="adam")
    parser.add_argument('--lr', type=float, help='learning rate', default=1e-4)
    parser.add_argument('--lr_decay', type=str, help='type of decay', choices=['cosine', 'step'], default='step')
    parser.add_argument('--lr_decay_rate', type=float, default=0.9, help='decay rate for learning rate (for step)')
    parser.add_argument('--lr_decay_epochs', type=int, nargs="+", help='steps of lr decay', default=[150, 200, 250])
    parser.add_argument('--lr_decay_step', type=int, help='decay rate step (overwrites lr_decay_epochs)', default=10)
    parser.add_argument('--momentum', type=float, help='momentum', default=0.9)
    parser.add_argument('--weight_decay', type=float, help='weight decay', default=5e-5)

    # Data
    parser.add_argument('--datasets', type=str, nargs='+', help='datasets to use',
                        choices=["adni"],
                        default=["adni"])
    parser.add_argument('--n_splits', type=int, default=5, help='number of splits for CV')
    parser.add_argument('--fold', type=int, default=-1, help='current fold (-1 for training on ALL data)')
    parser.add_argument('--tf', type=str, help='data augmentation',
                        choices=['none', 'crop', 'cutout', 'all'], default='none')

    # Loss
    parser.add_argument('--alpha', type=float, help='weight of InfoNCE and (1-a) norm', default=0.5)
    parser.add_argument('--epsilon', type=float, help='epsilon for Ɛ-SupInfoNCE', default=0.0)
    parser.add_argument('--temp', type=float, help='loss temperature', default=0.1)
    parser.add_argument('--k', type=float, help='proportionality constant', default=1)
    parser.add_argument('--n_views', type=int, help='num. of multiviews ', default=1)

    opts = parser.parse_args()

    if opts.batch_size > 256:
        print("Forcing warm")
        opts.warm = True

    if opts.lr_decay_step is not None:
        opts.lr_decay_epochs = list(range(opts.lr_decay_step, opts.epochs, opts.lr_decay_step))
        print(f"Computed decay epochs based on step ({opts.lr_decay_step}):", opts.lr_decay_epochs)

    if opts.warm:
        opts.warmup_from = 0.01
        opts.warm_epochs = 10
        if opts.lr_decay == 'cosine':
            eta_min = opts.lr * (opts.lr_decay_rate ** 3)
            opts.warmup_to = eta_min + (opts.lr - eta_min) * (
                    1 + math.cos(math.pi * opts.warm_epochs / opts.epochs)) / 2
        else:
            opts.milestones = opts.lr_decay_epochs
            opts.warmup_to = opts.lr

    if opts.fold == -1:
        print('Training on all data (fold = -1)')
        opts.fold = None
        opts.train_all = True
    else:
        opts.train_all = False

    opts.data_conf = []
    datasets = ["openbhb", "adni", "icbm", "oasis", "adniext"]
    for dataset in opts.datasets:
        if dataset not in datasets:
            print(f"Invalid dataset {dataset}")
            exit(1)

        opts.data_conf.append(datasets.index(dataset))
    opts.data_conf = sorted(opts.data_conf)
    opts.data_conf = "".join([str(d) for d in opts.data_conf])

    return opts


def get_transforms(opts):
    if opts.tf == 'none':
        aug = transforms.Lambda(lambda x: x)

    elif opts.tf == 'crop':
        aug = transforms.Compose([
            Crop((1, 121, 128, 121), type="random"),
            Pad((1, 128, 128, 128))
        ])

    elif opts.tf == 'cutout':
        aug = Cutout(patch_size=[1, 32, 32, 32], probability=0.5)

    elif opts.tf == 'all':
        aug = transforms.Compose([
            Cutout(patch_size=[1, 32, 32, 32], probability=0.5),
            Crop((1, 121, 128, 121), type="random"),
            Pad((1, 128, 128, 128))
        ])

    T_train = transforms.Compose([
        aug,
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    T_test = transforms.Compose([
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    return T_train, T_test


def load_data(opts, val=False, nview=True, load_followup=False, shuffle_train=True):
    T_train, T_test = get_transforms(opts)

    if nview:
        T_train = NViewTransform(T_train, opts.n_views)

    train_dataset = BigMRIDataset(opts.data_dir, transform=T_train, target=["control"], drop_duplicates=True,
                                  subset=["participant_id", "age"], fold=opts.fold,
                                  train=True, val=False, n_splits=opts.n_splits,
                                  datasets=opts.datasets, load_followup=load_followup)

    if val:
        val_dataset = BigMRIDataset(opts.data_dir, transform=T_test, target=["control"], drop_duplicates=True,
                                    subset=["participant_id", "age"], fold=opts.fold,
                                    train=True, val=True, n_splits=opts.n_splits,
                                    datasets=opts.datasets, load_followup=load_followup)

    test_dataset = BigMRIDataset(opts.data_dir, transform=T_test, target=["control"], drop_duplicates=True,
                                 subset=["participant_id", "age"], fold=opts.fold,
                                 train=False, n_splits=opts.n_splits,
                                 datasets=opts.datasets, load_followup=load_followup)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opts.batch_size,
                                               shuffle=shuffle_train, num_workers=8, persistent_workers=False)

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=opts.batch_size, shuffle=False,
                                              num_workers=8, persistent_workers=True)

    if val:
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=opts.batch_size, shuffle=False,
                                                num_workers=8, persistent_workers=True)
        return train_loader, val_loader, test_loader

    return train_loader, test_loader

def load_data_target(opts, val=False, nview=True, load_followup=False, shuffle_train=True,target=None):
    T_train, T_test = get_transforms(opts)

    if nview:
        T_train = NViewTransform(T_train, opts.n_views)

    dataset = BigMRIDataset(opts.data_dir, transform=T_train, target=[target], drop_duplicates=True,
                                  subset=["participant_id", "age"], fold=opts.fold,
                                  train=False, val=False, n_splits=opts.n_splits,
                                  datasets=opts.datasets, load_followup=load_followup)

    loader = torch.utils.data.DataLoader(dataset, batch_size=opts.batch_size, shuffle=False,
                                              num_workers=8, persistent_workers=True)

    return loader

def dataset_ADNI_diagnosis(opts):

    adni = ADNI(
        root=opts.data_dir,
        drop_duplicates=False,
        subset=["participant_id", "age"],
        fold=opts.fold,
        train=True,
        val=False,
        n_splits=opts.n_splits
    )

    # La funzione read_data ritorna X, df → salvalo
    _, df = adni.read_data(opts.data_dir, drop_duplicates=False,
                        subset=["participant_id", "age"],
                        fold=opts.fold, train=True, val=False,
                        n_splits=opts.n_splits)

    return(df['diagnosis'].unique())



def load_model(opts, use_head=True, load_loss=True, dataparellel=True):
    if 'resnet' in opts.model:
        model = models.SupConResNet(opts.model, feat_dim=128, use_head=use_head,
                                    normalize=False)
    elif 'alexnet' in opts.model:
        raise NotImplementedError("AlexNet not implemented")

    elif 'densenet121' in opts.model:
        raise NotImplementedError("DenseNet121 not implemented")

    else:
        raise ValueError("Unknown model", opts.model)

    if dataparellel and opts.device == 'cuda' and torch.cuda.device_count() > 1:
        print(f"Using multiple CUDA devices ({torch.cuda.device_count()})")
        model = torch.nn.DataParallel(model)
    model = model.to(opts.device)

    criterion = None

    if load_loss:
        criterion = losses.LongNormLoss(
            alpha=opts.alpha,
            temperature=opts.temp,
            epsilon=opts.epsilon,
            k=opts.k
        ).to(opts.device)

    return model, criterion


def load_optimizer(model, opts):
    if opts.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=opts.lr,
            momentum=opts.momentum,
            weight_decay=opts.weight_decay
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=opts.lr,
            weight_decay=opts.weight_decay
        )

    return optimizer


def avg_patient_similarity(features, patient_labels):
    """
    Compute average similarity between features of the same patient and different patients
    :param features:
    :param patient_labels:
    :return:
    """

    if len(features.shape) > 2:
        raise ValueError("`features` need to be [bsz, n_features],"
                         "got shape", features.shape)

    # Normalize features
    features = F.normalize(features, p=2, dim=1)

    # Compute similarity matrix
    sim_matrix = torch.matmul(features, features.T)

    # Compute mask for same patient
    patient_labels = patient_labels.contiguous().view(-1, 1)
    mask = torch.eq(patient_labels, patient_labels.T).float()

    # Compute similarity for same patient
    same_patient_sim = sim_matrix * mask

    # Compute similarity for different patients
    diff_patient_sim = sim_matrix * (1 - mask)

    same_patient_sim = same_patient_sim.sum() / mask.sum()
    diff_patient_sim = diff_patient_sim.sum() / (1 - mask).sum()

    return same_patient_sim, diff_patient_sim


def avg_positive_number(labels):
    """
    Compute the average number of positives for each label in the batch
    :param labels:
    :return:
    """

    if len(labels.shape) > 1:
        raise ValueError("`labels` need to be [bsz], got shape", labels.shape)

    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float()

    return mask.sum() / mask.shape[0]


def train(train_loader, model, criterion: losses.LongNormLoss, optimizer, opts, epoch):
    loss = AverageMeter()
    positive_number = AverageMeter()
    similarity_pos = AverageMeter()
    similarity_neg = AverageMeter()
    mae = MAE()
    consistency = AverageMeter(avoid_nan=True)
    batch_time = AverageMeter()
    data_time = AverageMeter()
    scaler = torch.cuda.amp.GradScaler() if opts.amp else None

    consistency_loss = losses.NormConsistencyLoss()

    model.train()
    t1 = time.time()
    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(train_loader):
        data_time.update(time.time() - t1)

        images = torch.cat(images, dim=0).to(opts.device)
        age_labels = age_labels.to(opts.device)
        participant_labels = participant_labels.to(opts.device)
        bsz = age_labels.shape[0]

        warmup_learning_rate(opts, epoch, idx, len(train_loader), optimizer)

        with torch.cuda.amp.autocast(scaler is not None):
            projected = model(images)

            projected = torch.split(projected, [bsz] * opts.n_views, dim=0)
            projected = torch.cat([f.unsqueeze(1) for f in projected], dim=1)

            running_loss = criterion(
                features=projected,
                patient_labels=participant_labels,
                age_labels=age_labels
            )

        optimizer.zero_grad()
        if scaler is None:
            running_loss.backward()
            if opts.clip_grad:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            optimizer.step()
        else:
            scaler.scale(running_loss).backward()
            if opts.clip_grad:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)

            scaler.step(optimizer)
            scaler.update()

        projected = projected.detach()
        loss.update(running_loss.item(), bsz)

        positive_number.update(avg_positive_number(participant_labels).item(), bsz)
        sp, sn = avg_patient_similarity(projected[:, 0], participant_labels)
        similarity_pos.update(sp.item(), bsz)
        similarity_neg.update(sn.item(), bsz)

        mae.update(torch.norm(projected[:, 0], p=2, dim=1), age_labels)
        consistency.update(consistency_loss(projected[:, 0], age_labels, participant_labels).item(), bsz)

        batch_time.update(time.time() - t1)
        t1 = time.time()
        eta = batch_time.avg * (len(train_loader) - idx)

        if (idx + 1) % opts.print_freq == 0:
            print(f"Train: [{epoch}][{idx + 1}/{len(train_loader)}]:\t"
                  f"BT {batch_time.avg:.3f}\t"
                  f"ETA {datetime.timedelta(seconds=eta)}\t"
                  f"loss {loss.avg:.3f}\t"
                  f"SP {similarity_pos.avg:.3f}\t"
                  f"SN {similarity_neg.avg:.3f}\t"
                  f"CNL {consistency.avg:.3f}\t"
                  f"MAE {mae.avg:.3f}")

    return (loss.avg, mae.avg, positive_number.avg, similarity_pos.avg,
            similarity_neg.avg, consistency.avg, batch_time.avg, data_time.avg)


@torch.no_grad()
def test(dataloader, model, opts):
    mae = MAE()
    consistency = AverageMeter(avoid_nan=True)
    batch_time = AverageMeter()
    data_time = AverageMeter()

    consistency_loss = losses.NormConsistencyLoss()

    model.eval()
    t1 = time.time()
    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(dataloader):
        data_time.update(time.time() - t1)

        images = images.to(opts.device)
        age_labels = age_labels.to(opts.device)
        projected = model(images)

        mae.update(torch.norm(projected, p=2, dim=1), age_labels)
        consistency.update(consistency_loss(projected, age_labels, participant_labels).item(), age_labels.shape[0])
        batch_time.update(time.time() - t1)
        t1 = time.time()

        if (idx + 1) % opts.print_freq == 0:
            print(f"Test: [{idx + 1}/{len(dataloader)}]:\t"
                  f"BT {batch_time.avg:.3f}\t"
                  f"CNL {consistency.avg:.3f}\t"
                  f"MAE {mae.avg:.3f}")

    return mae.avg, consistency.avg


def main():
    print("******** Aging Trajectories MRI - BigMRI training ********")
    opts = parse_arguments()

    set_seed(opts.trial)

    train_loader, test_loader = load_data(opts)
    model, criterion = load_model(opts)
    optimizer = load_optimizer(model, opts)

    model_name = opts.model
    if opts.warm:
        model_name = f"{model_name}_warm"
    if opts.amp:
        model_name = f"{model_name}_amp"

    method_name = "longnorm"

    optimizer_name = opts.optimizer
    if opts.clip_grad:
        optimizer_name = f"{optimizer_name}_clipgrad"

    run_name = (opts.prefix +
                f"{opts.data_conf}_"
                f"{model_name}_{method_name}_"
                f"{optimizer_name}_"
                f"tf_{opts.tf}_"
                f"lr{opts.lr}_{opts.lr_decay}_step{opts.lr_decay_step}_rate{opts.lr_decay_rate}_"
                f"wd{opts.weight_decay}_"
                f"bsz{opts.batch_size}_"
                f"trainall_{opts.train_all}_"
                f"alpha{opts.alpha}_temp{opts.temp}_views{opts.n_views}_k{opts.k}_"
                f"fold{opts.fold}_splits{opts.n_splits}_"
                f"trial{opts.trial}")
    tb_dir = os.path.join(opts.save_dir, "tensorboard", run_name)
    save_dir = os.path.join(opts.save_dir, f"bigmri_models", run_name)
    ensure_dir(tb_dir)
    ensure_dir(save_dir)

    opts.model_class = model.__class__.__name__
    opts.criterion = criterion.__class__.__name__
    opts.optimizer_class = optimizer.__class__.__name__

    start_epoch = 1
    if opts.restore:
        print("Restoring training....")
        save_file = os.path.join(save_dir, "weights.pth")
        print("Attempting to load", save_file)

        checkpoint = torch.load(save_file, map_location=opts.device)
        if checkpoint['epoch'] >= opts.epochs:
            print("Model already trained")
            exit(0)

        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Restored model from epoch {start_epoch}")

        # Copy old file to weights.pth.{epoch}
        shutil.copyfile(save_file, f"{save_file}.{checkpoint['epoch']}")

    wandb.init(
        project="brain-age-trajectories", config=opts,
        name=run_name + ("_restore" if opts.restore else ""),
        sync_tensorboard=True,
        settings=wandb.Settings(code_dir="/src"), tags=['to test']
    )
    wandb.run.log_code(root="/src", include_fn=lambda path: path.endswith(".py"))

    print('Config:', opts)
    print('Model:', model.__class__.__name__)
    print('Criterion:', criterion)
    print('Optimizer:', optimizer)
    print('Scheduler:', opts.lr_decay)

    writer = torch.utils.tensorboard.writer.SummaryWriter(tb_dir)
    if opts.amp:
        print("Using AMP")

    start_time = time.time()
    age_estimator, site_estimator = None, None

    for epoch in range(start_epoch, opts.epochs + 1):
        adjust_learning_rate(opts, optimizer, epoch)

        t1 = time.time()
        loss_train, mae_train, pn, ps, ns, cn_train, batch_time, data_time = train(
            train_loader, model,
            criterion, optimizer,
            opts, epoch
        )

        t2 = time.time()
        writer.add_scalar("train/loss", loss_train, epoch)
        writer.add_scalar("train/mae", mae_train, epoch)
        writer.add_scalar("train/positive_number_avg", pn, epoch)
        writer.add_scalar("train/similarity_pos_avg", ps, epoch)
        writer.add_scalar("train/similarity_neg_avg", ns, epoch)
        writer.add_scalar("train/consistency", cn_train, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]['lr'], epoch)
        writer.add_scalar("BT", batch_time, epoch)
        writer.add_scalar("DT", data_time, epoch)
        print(f"epoch {epoch}, total time {t2 - start_time:.2f}, epoch time {t2 - t1:.3f} loss {loss_train:.4f}")

        if epoch % opts.test_freq == 0 or epoch == opts.epochs:
            mae_test, cn_test = test(test_loader, model, opts)
            writer.add_scalar("test/mae", mae_test, epoch)
            writer.add_scalar("test/consistency", cn_test, epoch)
            print("Age MAE:", mae_train, mae_test)

        save_file = os.path.join(save_dir, "weights.pth")
        save_model(model, optimizer, age_estimator, site_estimator, opts, epoch, save_file)


if __name__ == '__main__':
    main()
