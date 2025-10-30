"""
Author: Carlo Alberto Barbano (carlo.barbano@unito.it)
Date: 29/03/24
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
from torchvision.utils import make_grid

import losses
import models
import util
from util import AverageMeter, MAE, ensure_dir, set_seed, arg2bool, save_model
from util import warmup_learning_rate, adjust_learning_rate

from main_infonce import get_transforms, load_data, load_optimizer
from main_infonce import load_model as load_encoder


def parse_arguments():
    parser = argparse.ArgumentParser(description="Aging trajectories in brain MRIs (decoder)",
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

    # Encoder
    parser.add_argument('--model', type=str, help='encoder model architecture', default='resnet18')
    parser.add_argument('--encoder_checkpoint', type=str, help='encoder checkpoint', required=True)

    # Model
    parser.add_argument('--decoder_conf', type=str, help='decoder config', default='A')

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

    # Loss
    parser.add_argument('--alpha', type=float, help='tradeoff between reconstruction losses', default=1.0)

    # Data
    parser.add_argument('--datasets', type=str, nargs='+', help='datasets to use',
                        choices=["adni"],
                        default=["adni"])
    parser.add_argument('--n_splits', type=int, default=5, help='number of splits for CV')
    parser.add_argument('--fold', type=int, default=-1, help='current fold (-1 for training on ALL data)')
    parser.add_argument('--tf', type=str, help='data augmentation',
                        choices=['none', 'crop', 'cutout', 'all'], default='none')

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

    opts.n_views = 1

    return opts


def train(train_loader, encoder, decoder, optimizer, criterion, opts, epoch):
    loss = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    scaler = torch.cuda.amp.GradScaler() if opts.amp else None

    encoder.eval()
    decoder.train()

    t1 = time.time()
    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(train_loader):
        data_time.update(time.time() - t1)

        images = torch.cat(images, dim=0).to(opts.device)
        # age_labels = age_labels.to(opts.device)
        # participant_labels = participant_labels.to(opts.device)
        bsz = images.shape[0]

        warmup_learning_rate(opts, epoch, idx, len(train_loader), optimizer)

        with torch.cuda.amp.autocast(scaler is not None):
            running_loss, _, _ = criterion(encoder, decoder, images)

        optimizer.zero_grad()
        if scaler is None:
            running_loss.backward()
            if opts.clip_grad:
                nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1)
            optimizer.step()
        else:
            scaler.scale(running_loss).backward()
            if opts.clip_grad:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1)

            scaler.step(optimizer)
            scaler.update()

        loss.update(running_loss.item(), bsz)
        batch_time.update(time.time() - t1)
        t1 = time.time()
        eta = batch_time.avg * (len(train_loader) - idx)

        if (idx + 1) % opts.print_freq == 0:
            print(f"Train: [{epoch}][{idx + 1}/{len(train_loader)}]:\t"
                  f"BT {batch_time.avg:.3f}\t"
                  f"ETA {datetime.timedelta(seconds=eta)}\t"
                  f"loss {loss.avg:.3f}\t")

    return loss.avg, batch_time.avg, data_time.avg


@torch.no_grad()
def test(dataloader, encoder, decoder, criterion, opts):
    loss = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    encoder.eval()
    decoder.eval()

    t1 = time.time()
    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(dataloader):
        data_time.update(time.time() - t1)

        images = images.to(opts.device)
        # age_labels = age_labels.to(opts.device)
        bsz = images.shape[0]

        running_loss, _, _ = criterion(encoder, decoder, images)
        loss.update(running_loss.item(), bsz)
        batch_time.update(time.time() - t1)
        t1 = time.time()

        if (idx + 1) % opts.print_freq == 0:
            print(f"Test: [{idx + 1}/{len(dataloader)}]:\t"
                  f"BT {batch_time.avg:.3f}\t"
                  f"loss {loss.avg:.3f}\t")

    return loss.avg


def load_model(opts):
    model = models.ResidualDecoder3D(
        config=models.decoder3d.CONFIGS[opts.decoder_conf],
        target_size=(121, 145, 121), bottleneck_size=(1, 1, 1)
    )

    if opts.device == 'cuda' and torch.cuda.device_count() > 1:
        print(f"Using multiple CUDA devices ({torch.cuda.device_count()})")
        model = torch.nn.DataParallel(model)
    model = model.to(opts.device)

    def criterion(encoder, decoder, x):
        with torch.no_grad():
            projected = encoder(x)
        reconstructed = decoder(projected)

        reprojected = projected
        if opts.alpha < 1.0:
            reprojected = encoder(reconstructed)

        loss = opts.alpha*F.l1_loss(reconstructed, x) + (1-opts.alpha)*F.l1_loss(reprojected, projected)
        return loss, projected, reconstructed

    return model, criterion


def main():
    print("******** Aging Trajectories MRI - BigMRI training ********")
    opts = parse_arguments()
    set_seed(opts.trial)

    train_loader, test_loader = load_data(opts)
    encoder, _ = load_encoder(opts, load_loss=False, dataparellel=False)
    print("=> Loading encoder checkpoint from", opts.encoder_checkpoint)
    encoder_checkpoint = torch.load(opts.encoder_checkpoint, map_location=opts.device)
    encoder.load_state_dict(encoder_checkpoint['model'])
    if opts.device == "cuda" and torch.cuda.device_count() > 1:
        encoder = torch.nn.DataParallel(encoder)
    encoder = encoder.to(opts.device)

    decoder, criterion = load_model(opts)
    optimizer = load_optimizer(decoder, opts)

    model_name = opts.decoder_conf
    if opts.warm:
        model_name = f"{model_name}_warm"
    if opts.amp:
        model_name = f"{model_name}_amp"

    optimizer_name = opts.optimizer
    if opts.clip_grad:
        optimizer_name = f"{optimizer_name}_clipgrad"

    run_name = (opts.prefix +
                f"{opts.data_conf}_"
                f"decoder{model_name}_"
                f"{optimizer_name}_"
                f"tf_{opts.tf}_"
                f"alpha{opts.alpha}_"
                f"lr{opts.lr}_{opts.lr_decay}_step{opts.lr_decay_step}_rate{opts.lr_decay_rate}_"
                f"wd{opts.weight_decay}_"
                f"bsz{opts.batch_size}_"
                f"trainall_{opts.train_all}_"
                f"fold{opts.fold}_splits{opts.n_splits}_"
                f"trial{opts.trial}")
    encoder_dir = os.path.dirname(opts.encoder_checkpoint)
    tb_dir = os.path.join(opts.save_dir, "tensorboard", encoder_dir, run_name)
    save_dir = os.path.join(opts.save_dir, f"bigmri_models", encoder_dir, run_name)
    ensure_dir(tb_dir)
    ensure_dir(save_dir)

    opts.encoder_class = encoder.__class__.__name__
    opts.model_class = decoder.__class__.__name__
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

        decoder.load_state_dict(checkpoint['model'])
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

    print(decoder)
    util.pretty_print_args(opts)
    print('Model:', decoder.__class__.__name__)
    print('Criterion:', criterion)
    print('Optimizer:', optimizer)
    print('Scheduler:', opts.lr_decay)

    writer = torch.utils.tensorboard.writer.SummaryWriter(tb_dir)
    if opts.amp:
        print("Using AMP")

    test_batch = next(iter(test_loader))
    test_images = test_batch[0].to(opts.device)
    test_images = test_images[:8]
    writer.add_images(
        "test/images",
        test_images[:, :, :, 47],
        0
    )

    start_time = time.time()
    age_estimator, site_estimator = None, None

    for epoch in range(start_epoch, opts.epochs + 1):
        adjust_learning_rate(opts, optimizer, epoch)

        t1 = time.time()
        loss_train, batch_time, data_time = train(
            train_loader, encoder=encoder,
            decoder=decoder, criterion=criterion,
            optimizer=optimizer, opts=opts,
            epoch=epoch
        )
        t2 = time.time()

        writer.add_scalar("train/loss", loss_train, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]['lr'], epoch)
        writer.add_scalar("BT", batch_time, epoch)
        writer.add_scalar("DT", data_time, epoch)
        print(f"epoch {epoch}, total time {t2 - start_time:.2f}, epoch time {t2 - t1:.3f} loss {loss_train:.4f}")

        if epoch % opts.test_freq == 0 or epoch == opts.epochs:
            loss_test = test(test_loader, encoder=encoder, decoder=decoder,
                             criterion=criterion, opts=opts)
            writer.add_scalar("test/loss", loss_test, epoch)
            print("Loss test:", loss_test)

            with torch.no_grad():
                reconstructed = decoder(encoder(test_images))
                writer.add_images(
                    "test/reconstructed",
                    reconstructed[:, :, :, 47],
                    0
                )

        save_file = os.path.join(save_dir, "weights.pth")
        save_model(decoder, optimizer, age_estimator, site_estimator, opts, epoch, save_file)


if __name__ == '__main__':
    main()
