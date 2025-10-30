import argparse
import datetime
import math
import os
import shutil
import time
import numpy as np
import os
import torch

import torch
import torch.utils.data
import torch.utils.tensorboard
import torch.nn.functional as F
import wandb
import matplotlib.pyplot as plt
from torch import nn

import losses
import torch_segmentation_3d as seg3d
import models
import util
import train_age_3D_Regressor

from util import AverageMeter, MAE, ensure_dir, set_seed, arg2bool, save_model
from util import warmup_learning_rate, adjust_learning_rate

from data_service import load_data, load_data_target, load_optimizer
from data_service import get_dict_partecipant_mris, get_data_fromPID, pick_valid_pid_from_dict
from main_infonce import avg_positive_number, avg_patient_similarity

from regressor_norm_age import plot_mae_on_gap, mae_age_estimator_norm_onShift
from plot_image import plot_graph_double_value

from plot_3dImage_metrics import log_mean_metrics_two_loaders_vs_ageGap,log_gapwise_metrics_two_loaders
from print_mri_and_recon import print_MRI_and_recostructedMRI
from voxelWise_diff_single_MRI import compare_patient_progression
from voxelWise_diff_avg_yeo import print_avg_diff_t0_t1_t1gen, yeo7_error_overlay_pipeline
from pca_on_latent_space import plot_latent_space, plot_latent_space_full
from TM_10_test_age_Regressor import test_age_3D_regressor_loader,test_age_3D_regressor_model,test_age_3D_regressor_shift, print_mae_shifted, print_mae, print_all_graph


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
    parser.add_argument('--just_test', help='restore training at last epoch', default=False)
    # Data
    parser.add_argument('--data_dir', type=str, help='path of data dir', default='/data')
    parser.add_argument('--save_regressor_dir', type=str, help='path of data dir', default='/data')
    
    # Encoder
    parser.add_argument('--encoder', type=str, help='encoder architecture', default='resnet18')
    parser.add_argument('--encoder_checkpoint', type=str, help='encoder checkpoint', default=None)

    # Model
    parser.add_argument('--model', type=str, help='unet architecture', default='unet')
    parser.add_argument('--regressor_model', type=str, help='unet architecture', default='resnet18')
    parser.add_argument('--bottleneck', type=arg2bool, help='use small bottleneck (AvgPool)', default=False)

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
    parser.add_argument('--l1', type=float, help='lambda1 (reconstruction loss)', default=1)
    parser.add_argument('--l2', type=float, help='lambda2 (InfoNCE loss)', default=1)
    parser.add_argument('--l3', type=float, help='lambda3 (norm loss)', default=1)
    parser.add_argument('--l4', type=float, help='lambda4 (encoder consistency loss)', default=1)
    parser.add_argument('--l5', type=float, help='lambda5 (decoder consistency loss)', default=1)

    parser.add_argument('--epsilon', type=float, help='epsilon for Ɛ-SupInfoNCE', default=0.0)
    parser.add_argument('--temp', type=float, help='loss temperature', default=0.1)
    parser.add_argument('--k', type=float, help='proportionality constant', default=1)
    parser.add_argument('--n_views', type=int, help='num. of multiviews ', default=1)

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

    return opts

def load_model(opts):
    print("=> Cache location:", torch.hub.get_dir())
    model = seg3d.models.Unet(
        encoder_name=opts.encoder,
        encoder_weights="imagenet",
        in_channels=1, classes=1,
        decoder_exact=False,
        interp_output_size=True
    )

    if opts.bottleneck:
        model.encoder.layer4 = nn.Sequential(
            model.encoder.layer4,
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )

    if opts.encoder_checkpoint is not None:
        raise NotImplementedError("Loading encoder checkpoint not implemented")

    if opts.device == 'cuda' and torch.cuda.device_count() > 1:
        print(f"Using multiple CUDA devices ({torch.cuda.device_count()})")
        model = torch.nn.DataParallel(model)
    model = model.to(opts.device)

    reconstruction_loss = nn.L1Loss().to(opts.device)
    longitudinal_loss = losses.LongNormLoss(
        lambdas=(opts.l2, opts.l3),
        temperature=opts.temp,
        epsilon=opts.epsilon,
        k=opts.k
    )

    def criterion(x, x_pred, features, patient_labels, age_labels):
        loss = opts.l1 * reconstruction_loss(x, x_pred)
        loss += longitudinal_loss(
            features=features,
            patient_labels=patient_labels,
            age_labels=age_labels
        )
        return loss

    return model, criterion

def do_forward(model, x):
    activations = []

    def get_activations(self, input, output):
        for idx, features in enumerate(output):
            activations.append(features)
    
    if hasattr(model, 'encoder'):
        handle = model.encoder.register_forward_hook(get_activations)
    else:
        handle = model.module.encoder.register_forward_hook(get_activations)
    output = model(x)
    handle.remove()

    return activations, output

def train(train_loader, model, optimizer, criterion, opts, epoch):
    loss = AverageMeter()
    positive_number = AverageMeter()
    similarity_pos = AverageMeter()
    similarity_neg = AverageMeter()
    mae = MAE()
    consistency_loss = losses.CompConsistencyLoss()
    reconstruction_loss = nn.L1Loss().to(opts.device)
    rec_consistency_loss = losses.ReconstructionConsistencyLoss()
    consistency = AverageMeter(avoid_nan=True)
    rec_consistency = AverageMeter()
    rec_loss = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    scaler = torch.cuda.amp.GradScaler() if opts.amp else None

    model.train()

    t1 = time.time()
    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(train_loader):
        data_time.update(time.time() - t1)

        shape = images.shape[2:]
        images = images.view(-1, *shape).to(opts.device)
        age_labels = age_labels.view(-1).to(opts.device)
        participant_labels = participant_labels.view(-1).to(opts.device)
        bsz = age_labels.shape[0]

        warmup_learning_rate(opts, epoch, idx, len(train_loader), optimizer)

        with torch.cuda.amp.autocast(scaler is not None):
            activations, x_pred = do_forward(model, images)
            projected = activations[-1].view(bsz * opts.n_views, -1)

            projected = projected.unsqueeze(1)  # add fake n_views dim (we don't have multiviews
            # projected = torch.split(projected, [bsz] * opts.n_views, dim=0)
            # projected = torch.cat([f.unsqueeze(1) for f in projected], dim=1)

            running_loss = criterion(
                x=images,
                x_pred=x_pred,
                features=projected,
                patient_labels=participant_labels,
                age_labels=age_labels
            )
            # Esplicito calcolo della reconstruction loss
            rec_loss.update(reconstruction_loss(x_pred, images).item() ,bsz)

            with torch.set_grad_enabled(opts.l4 > 0):
                running_encoder_consistency = consistency_loss(projected[:, 0], age_labels, participant_labels)
            if opts.l4 > 0 and not torch.isnan(running_encoder_consistency):
                running_loss += opts.l4 * running_encoder_consistency

            with torch.set_grad_enabled(opts.l5 > 0):
                running_rec_consistency = rec_consistency_loss(
                    x=images.view(-1, 2, *shape),
                    age_labels=age_labels.view(-1, 2),
                    features=activations,
                    model=model
                )[0]
            if opts.l5 > 0:
                running_loss += opts.l5 * running_rec_consistency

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
        consistency.update(running_encoder_consistency.item(), bsz)
        rec_consistency.update(running_rec_consistency.item(), bsz)

        batch_time.update(time.time() - t1)
        t1 = time.time()
        eta = batch_time.avg * (len(train_loader) - idx)

        if (idx + 1) % opts.print_freq == 0:
            print(f"Train: [{epoch}][{idx + 1}/{len(train_loader)}]:\t"
                  f"BT {batch_time.avg:.3f}\t"
                  f"ETA {datetime.timedelta(seconds=eta)}\t"
                  f"loss {loss.avg:.3f}\t"
                  f"rec_loss {rec_loss.avg:.3f}\t"
                  f"SP {similarity_pos.avg:.3f}\t"
                  f"SN {similarity_neg.avg:.3f}\t"
                  f"ECL {consistency.avg:.3f}\t"
                  f"RCL {rec_consistency.avg:.3f}\t"
                  f"MAE {mae.avg:.3f}")

    return (loss.avg, rec_loss.avg, mae.avg, positive_number.avg, similarity_pos.avg,
            similarity_neg.avg, consistency.avg, rec_consistency.avg,
            batch_time.avg, data_time.avg)

@torch.no_grad()
def test(dataloader, model, criterion, opts):
    loss = AverageMeter()
    reconstruction_loss = nn.L1Loss().to(opts.device)
    mae = MAE()
    consistency = AverageMeter(avoid_nan=True)
    consistency_loss = losses.CompConsistencyLoss()
    rec_consistency = AverageMeter()
    rec_loss = AverageMeter()
    rec_consistency_loss = losses.ReconstructionConsistencyLoss()

    batch_time = AverageMeter()
    data_time = AverageMeter()

    model.eval()
    t1 = time.time()

    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(dataloader):
        data_time.update(time.time() - t1)

        shape = images.shape[2:]
        images = images.view(-1, *shape).to(opts.device)
        age_labels = age_labels.view(-1).to(opts.device)
        participant_labels = participant_labels.view(-1).to(opts.device)
        bsz = age_labels.shape[0]

        features, x_pred = do_forward(model, images)
        projected = features[-1].view(bsz, -1)

        running_loss = criterion(
            x=images,
            x_pred=x_pred,
            features=projected.unsqueeze(1),
            patient_labels=participant_labels,
            age_labels=age_labels
        )

        loss.update(running_loss.item(), bsz)
        mae.update(torch.norm(projected, p=2, dim=1), age_labels)
        consistency.update(consistency_loss(projected, age_labels, participant_labels).item(), age_labels.shape[0])

        rec_consistency.update(
            rec_consistency_loss(
                x=images.view(-1, 2, *shape),
                age_labels=age_labels.view(-1, 2),
                features=features,
                model=model
            )[0].item(),
            bsz
        )
        rec_loss.update(reconstruction_loss(x_pred, images).item() ,bsz)

        batch_time.update(time.time() - t1)
        t1 = time.time()

        if (idx + 1) % opts.print_freq == 0:
            print(f"Test: [{idx + 1}/{len(dataloader)}]:\t"
                  f"BT {batch_time.avg:.3f}\t"
                  f"loss {loss.avg:.3f}\t"\
                  f"rec_loss {rec_loss.avg:.3f}\t"
                  f"ECL {consistency.avg:.3f}\t"
                  f"RCL {rec_consistency.avg:.3f}\t"
                  f"MAE {mae.avg:.3f}")

    return loss.avg,rec_loss.avg, mae.avg, consistency.avg, rec_consistency.avg

@torch.no_grad()
def train_age_estimator(train_loader, test_loader, model, opts):
    def get_features(dataloader):
        x_all, y_all = [], []
        for idx, (images, age_labels, _, _, _, _) in enumerate(dataloader):
            shape = images.shape[2:]
            images = images.view(-1, *shape).to(opts.device)
            age_labels = age_labels.view(-1).to(opts.device)
            bsz = age_labels.shape[0]

            features, x_pred = do_forward(model, images)
            projected = features[-1].view(bsz, -1)

            x_all.append(torch.norm(projected, p=2, dim=1).detach().to("cpu", non_blocking=True))
            y_all.append(age_labels.to("cpu", non_blocking=True))

        return torch.cat(x_all, dim=0).view(-1, 1).numpy(), torch.cat(y_all, dim=0).numpy()

    x_train, y_train = get_features(train_loader)
    x_test, y_test = get_features(test_loader)

    age_estimator = models.AgeEstimator()
    mae_train = age_estimator.fit(x_train, y_train)
    mae_test = age_estimator.score(x_test, y_test)

    return mae_train, mae_test, age_estimator

def plot_rec_loss_h_a(rec_loss_test_list, rec_loss_test_ad_list, epochs_list, writer, opts):
    plt.figure()
    plt.plot(epochs_list, rec_loss_test_list, label="Healthy", color="green", marker="o")
    plt.plot(epochs_list, rec_loss_test_ad_list, label="AD", color="red", marker="o")

    plt.xlabel("Epochs")
    plt.ylabel("Reconstruction Loss")
    plt.title("Confronto Reconstruction Loss (Healthy vs AD)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    wandb.log({"03/RecLoss_vs_Epochs": wandb.Image(plt)})
    plt.close()

def load_age_3D_Regressor(opts, save_dir, model_name, train_loader):
    print("restore age_3D_Regressor from dir", save_dir)
    ckpt_path = os.path.join(save_dir, "weights.pth")
    
    if not os.path.isfile(ckpt_path): train_age_3D_Regressor.train_age_3D_Regressor(train_loader, model_name, save_dir)
    else: print("restoring age_3D_Regressor from file", ckpt_path)

    model, _= train_age_3D_Regressor.load_model(model_name, opts.device)
    ckpt = torch.load(ckpt_path, map_location=opts.device)
    state = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    model.load_state_dict(state, strict=True)  # usa strict=False se le chiavi non combaciano
    model.eval()
    return model

@torch.no_grad()
def print_data_shape(model,dataloader,opts,tag="Test before training"):
    """
    Stampa le feature norm e l'output del modello per il dataloader
    """
    x_all, y_all = [], []
    for idx, (images, age_labels, _, _, _, _) in enumerate(dataloader):
        shape = images.shape[2:]
        images = images.view(-1, *shape).to(opts.device)
        age_labels = age_labels.view(-1).to(opts.device)
        bsz = age_labels.shape[0]

        print(f"images shape (for bsx): {images.shape}")
        features, x_pred = do_forward(model, images)
        print(f"len feature: {len(features)}")
        print(f"feature shape all (for bsx) last: {features[-1].shape}")

        print(f"output shape (for bsx): {x_pred.shape}")
        return 

def print_dataset_data(train_loader,test_loader,ad_loader):
    train_dict= get_dict_partecipant_mris(train_loader)
    test_dict= get_dict_partecipant_mris(test_loader)
    ad_dict= get_dict_partecipant_mris(ad_loader)

    print(f"numero soggetti train: {len(train_dict)}")
    print(f"numero soggetti test: {len(test_dict)}")
    print(f"numero soggetti ad: {len(ad_dict)}")

    print(f"numero mri train: {sum([len(v) for k,v in train_dict.items()])}")
    print(f"numero mri test: {sum([len(v) for k,v in test_dict.items()])}")
    print(f"numero mri ad: {sum([len(v) for k,v in ad_dict.items()])}")

def dataset_scan_age_stats(dataloader):
    """
    Usa get_dict_partecipant_mris(dataloader) -> {pid: [(age, global_idx), ...]}
    Ritorna un dict con:
      - n_patients
      - n_scans_total
      - scans_per_patient: mean/min/max (+ pids corrispondenti)
      - age_overall: mean/min/max su TUTTE le scans
      - per_patient_age: mean dei (mean/min/max) per paziente (riassunto utile)
    """
    d = get_dict_partecipant_mris(dataloader)            # {pid: [(age, idx), ...]}
    n_patients = len(d)

    # --- conteggi scans per paziente ---
    counts = np.array([len(lst) for lst in d.values()], dtype=int)
    n_scans_total   = int(counts.sum())
    mean_scans_pp   = float(counts.mean()) if counts.size else float("nan")
    min_scans_pp    = int(counts.min())   if counts.size else 0
    max_scans_pp    = int(counts.max())   if counts.size else 0
    pid_min = [pid for pid, lst in d.items() if len(lst) == min_scans_pp]
    pid_max = [pid for pid, lst in d.items() if len(lst) == max_scans_pp]

    # --- età di TUTTE le scans ---
    ages_all = np.array([age for lst in d.values() for (age, _) in lst], dtype=float)
    age_mean = float(ages_all.mean()) if ages_all.size else float("nan")
    age_min  = float(ages_all.min())  if ages_all.size else float("nan")
    age_max  = float(ages_all.max())  if ages_all.size else float("nan")

    # --- riassunti età per paziente (opzionali ma utili) ---
    per_pt_means = np.array([np.mean([age for age, _ in lst]) for lst in d.values()], dtype=float) if n_patients else np.array([])
    per_pt_mins  = np.array([np.min ([age for age, _ in lst]) for lst in d.values()], dtype=float) if n_patients else np.array([])
    per_pt_maxs  = np.array([np.max ([age for age, _ in lst]) for lst in d.values()], dtype=float) if n_patients else np.array([])

    stats = {
        "n_patients": n_patients,
        "n_scans_total": n_scans_total,
        "scans_per_patient": {
            "mean": mean_scans_pp,
            "min": min_scans_pp, "pid_min": pid_min,
            "max": max_scans_pp, "pid_max": pid_max,
        },
        "age_overall": {
            "mean": age_mean, "min": age_min, "max": age_max,
        },
        "per_patient_age": {
            "mean_of_means": float(per_pt_means.mean()) if per_pt_means.size else float("nan"),
            "mean_of_mins" : float(per_pt_mins.mean())  if per_pt_mins.size  else float("nan"),
            "mean_of_maxs" : float(per_pt_maxs.mean())  if per_pt_maxs.size  else float("nan"),
        },
    }
    return stats

def main():
    print("******** Aging Trajectories MRI - BigMRI training ********")
    opts = parse_arguments()
    set_seed(opts.trial)

    # load datadet
    train_loader, test_loader = load_data(opts, nview=False, load_followup=True)
    ad_loader = load_data_target(opts, nview=False, load_followup=True,target="AD")

    # load model
    model, criterion = load_model(opts)
    optimizer = load_optimizer(model, opts)

    model_name = opts.model
    if opts.warm:
        model_name = f"{model_name}_warm"
    if opts.amp:
        model_name = f"{model_name}_amp"

    optimizer_name = opts.optimizer
    if opts.clip_grad:
        optimizer_name = f"{optimizer_name}_clipgrad"

    run_name = (opts.prefix +
                f"{opts.data_conf}_"
                f"{model_name}_{opts.encoder}_"
                f"{'bottleneck_' if opts.bottleneck else ''}"
                f"{optimizer_name}_"
                f"tf_{opts.tf}_"
                f"lambdas{opts.l1}_{opts.l2}_{opts.l3}_{opts.l4}_{opts.l5}_"
                f"temp{opts.temp}_eps{opts.epsilon}_views{opts.n_views}_k{opts.k}_"
                f"lr{opts.lr}_{opts.lr_decay}_step{opts.lr_decay_step}_rate{opts.lr_decay_rate}_"
                f"wd{opts.weight_decay}_"
                f"bsz{opts.batch_size}_"
                f"trainall_{opts.train_all}_"
                f"fold{opts.fold}_splits{opts.n_splits}_"
                f"trial{opts.trial}")
    tb_dir = os.path.join(opts.save_dir, "tensorboard", run_name)
    save_dir = os.path.join(opts.save_dir, f"bigmri_models", run_name)
    ensure_dir(tb_dir)
    ensure_dir(save_dir)

    opts.model_class = model.__class__.__name__
    opts.criterion = criterion.__class__.__name__
    opts.optimizer_class = optimizer.__class__.__name__

    # Start wandb
    wandb.init(
        project="brain-age-trajectories", config=opts,
        name=run_name + ("_restore" if opts.restore else ""),
        sync_tensorboard=True,
        settings=wandb.Settings(code_dir="/src"), tags=['to test']
    )
    wandb.run.log_code(root="/src", include_fn=lambda path: path.endswith(".py"))
    writer = torch.utils.tensorboard.writer.SummaryWriter(tb_dir)

    save_file = os.path.join(save_dir, "weights.pth")
    start_epoch = 1
    # if restore: restart the training
    # if just_test: load the model at last epoch and make only test (no train / no save)
    if opts.restore or opts.just_test and os.path.isfile(save_file):
        print("Restoring training....")
        print("Attempting to load", save_file)

        checkpoint = torch.load(save_file, map_location=opts.device)
        if opts.restore and checkpoint['epoch'] >= opts.epochs:
            print("Model already trained")
            exit(0)
        if opts.just_test:
            start_epoch = opts.epochs
        else:
            start_epoch = checkpoint['epoch'] + 1
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"Restored model from epoch {start_epoch}")

        # Copy old file to weights.pth.{epoch}
        # shutil.copyfile(save_file, f"{save_file}.{checkpoint['epoch']}")

    # load regressor (3D image -- age)
    age_3D_regressor = load_age_3D_Regressor(opts, f"{opts.save_regressor_dir}{opts.regressor_model}_300e_fold{opts.fold}/", opts.regressor_model, train_loader)

    # print model and opts
    print(model)
    util.pretty_print_args(opts)
    print('Model:', model.__class__.__name__)
    print('Criterion:', criterion)
    print('Optimizer:', optimizer)
    print('Scheduler:', opts.lr_decay)
    if opts.amp: print("Using AMP")

    #load single pid of test
    pid_test = pick_valid_pid_from_dict(get_dict_partecipant_mris(test_loader),min_mri=3,min_years_gap=4)
    if pid_test==None: pid_test = pick_valid_pid_from_dict(get_dict_partecipant_mris(test_loader),min_mri=2,min_years_gap=2)
    test_list_mri = get_data_fromPID(test_loader,pid_test)

    # test image 0
    test_image_0 = test_list_mri[0]['image'].to(opts.device)
    test_age_0 = test_list_mri[0]['age_label'][0].item()

    start_time = time.time()

    rec_loss_test_list = []; rec_loss_test_ad_list = []; 
    epochs_list = []
    mae_est_sim_ad_list = []; mae_est_sim_test_list = []

    for epoch in range(start_epoch, opts.epochs + 1):
        adjust_learning_rate(opts, optimizer, epoch)


        if opts.just_test is False:
            t1 = time.time()
            loss_train, rec_loss_train, mae_train, pn, ps, ns, cn_train, rcl_train, batch_time, data_time = train(
                train_loader,
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                opts=opts,
                epoch=epoch
            )
            t2 = time.time()
            print(f"epoch {epoch}, total time {t2 - start_time:.2f}, epoch time {t2 - t1:.3f} loss {loss_train:.4f}")
            writer.add_scalar("train/loss", loss_train, epoch)
            writer.add_scalar("train/rec_loss", rec_loss_train, epoch)
            writer.add_scalar("train/mae", mae_train, epoch)
            writer.add_scalar("train/positive_number_avg", pn, epoch)
            writer.add_scalar("train/similarity_pos_avg", ps, epoch)
            writer.add_scalar("train/similarity_neg_avg", ns, epoch)
            writer.add_scalar("train/consistency", cn_train, epoch)
            writer.add_scalar("train/rec_consistency", rcl_train, epoch)
            writer.add_scalar("lr", optimizer.param_groups[0]['lr'], epoch)
            writer.add_scalar("BT", batch_time, epoch)
            writer.add_scalar("DT", data_time, epoch)

        if epoch % opts.test_freq == 0 or epoch == opts.epochs:
            print(f"Testing at epoch {epoch}...")
            epochs_list.append(epoch)

            # DATASET DATA STATS E PRINT PRE-TRAINING
            print("--- Print Data Shapes and Stats ---")
            print_data_shape(model,test_loader,opts,tag="Test before training")
            print_dataset_data(train_loader,test_loader,ad_loader)
            print(f"train dataset stats: {dataset_scan_age_stats(train_loader)}")
            print(f"test dataset stats: {dataset_scan_age_stats(test_loader)}")
            print(f"ad dataset stats: {dataset_scan_age_stats(ad_loader)}")
            # --------------------------------------------------------------------------------------
            
            # AGE ESTIMATOR on norm and age
            print("--- Age Estimator on Norm ---")
            mae_est_train, mae_est_test, age_estimator = train_age_estimator(train_loader, test_loader, model, opts)
            writer.add_scalar("train/est_mae", mae_est_train, epoch)
            writer.add_scalar("test/est_mae", mae_est_test, epoch)
            # --------------------------------------------------------------------------------------
            
            # TEST ON HEALTHY AND AD DATASETS 
            print("--- Testing on Healthy and AD datasets ---")
            loss_test_ad, rec_loss_test_ad, mae_test_ad, cn_test_ad, rcl_test_ad = test(ad_loader, model, criterion, opts)
            writer.add_scalar("03/ad_loss", loss_test_ad, epoch)
            writer.add_scalar("03/ad_rec_loss", rec_loss_test_ad, epoch)
            writer.add_scalar("03/ad_mae", mae_test_ad, epoch)
            loss_test, rec_loss_test, mae_test, cn_test, rcl_test = test(test_loader, model, criterion, opts)
            writer.add_scalar("03/ts_loss", loss_test, epoch)
            writer.add_scalar("03/ts_rec_loss", rec_loss_test, epoch)
            writer.add_scalar("03/ts_mae", mae_test, epoch)
            writer.add_scalar("03/consistency", cn_test, epoch)
            writer.add_scalar("03/rec_consistency", rcl_test, epoch)
            rec_loss_test_list.append(rec_loss_test)
            rec_loss_test_ad_list.append(rec_loss_test_ad)
            # --------------------------------------------------------------------------------------
            
            # PLOT IMAGE METRICS ON AGE GAP
            print("--- Plot Metrics on Age Gap ---")
            log_gapwise_metrics_two_loaders(wandb, model, opts, test_loader, ad_loader,bin_years=0.5, title_prefix="04_1/Per-Gap Means")
            (t_mae, t_rmse, t_psnr, t_ssim), (a_mae, a_rmse, a_psnr, a_ssim) = log_mean_metrics_two_loaders_vs_ageGap(wandb, model, opts, test_loader, ad_loader, title_prefix="04_2/Global Means") # stampa metriche singole come barre (same value return_mean_metrics_two_loaders)
            print(f"test mae: {t_mae} rmse: {t_rmse} psnr: {t_psnr} ssim: {t_ssim}")
            print(f"ad mae: {a_mae} rmse: {a_rmse} psnr: {a_psnr} ssim: {a_ssim}")
            # --------------------------------------------------------------------------------------
            
            # PRINT SINGLE MRI AND RECONSTRUCTED
            print("5_Single_MRI_Visualization")
            print_MRI_and_recostructedMRI(wandb,model,test_image_0, test_list_mri, test_age_0, opts, tag_prefix="05/Print Single MRI")
            # --------------------------------------------------------------------------------------
            
            # COMPARE SINGLE PATIENT PROGRESSION
            print("6_Voxel_wise_Differences")
            grid = compare_patient_progression(wandb, model, test_loader, opts, tag_prefix="06/Comparison IMG test")
            wandb.log({"06/Comparison IMG test/3D grid": wandb.Image(grid.unsqueeze(0))})
            grid = compare_patient_progression(wandb, model, ad_loader, opts, tag_prefix="06/Comparison IMG ad")
            wandb.log({"06/Comparison IMG ad/3D grid": wandb.Image(grid.unsqueeze(0))})
            # --------------------------------------------------------------------------------------

            # COMPARE AVERAGE PATIENT PROGRESSION
            # imgt1vt1g ha shape [D,H,W]: (profondità, altezza, larghezza),
            print("7_Mean_Recostruction_Voxel_wise_Error")
            imgt0vt1_ts, imgt0vt1g_ts, imgt1vt1g_ts = print_avg_diff_t0_t1_t1gen(wandb, model, opts, test_loader, tag="07_1/mean_alpha_heat")
            imgt0vt1_ad, imgt0vt1g_ad, imgt1vt1g_ad = print_avg_diff_t0_t1_t1gen(wandb, model, opts, ad_loader, tag="07_1/mean_alpha_heat") # gap=3, delta_gap=0.3) #             
            # calcolo errore assoluto
            imgt1vt1g= np.abs(imgt1vt1g_ad - imgt1vt1g_ts)
            # stampa mappe 3D
            pair = yeo7_error_overlay_pipeline(
                wandb,
                err_vol_3d=imgt1vt1g_ts,                    # <--- il volume 3D
                atlas_path="/scratch/aging-trajectories-mri/nilearn_data/Yeo_JNeurophysiol11_MNI152/Yeo2011_7Networks_MNI152_FreeSurferConformed1mm.nii.gz",
                ref_affine=None,                           
                axis=2,                                    # assiale (2), coronale (1), sagittale (0)
                slice_idx=None,                            # centrale
                title="07_3/t1vst1gen_Error_Yeo-7"
            )
            # --------------------------------------------------------------------------------------

            # AGE ESTIMATOR ON SIMULATED SHIFTED MRI (with regressor nomr--age)
            print("8_Age_Error_for_Shifted_MRIs")
            mae_est_sim_train, mae_est_sim_test, mae_est_sim_ad, age_estimator = mae_age_estimator_norm_onShift(
                train_loader, 
                test_loader,
                ad_loader, 
                model, 
                opts, 
                delta=[1,2,3,5,7]
            )
            writer.add_scalar("08/estSim_mae", mae_est_sim_test, epoch)
            writer.add_scalar("08/estSim_mae_AD", mae_est_sim_ad, epoch)
            mae_est_sim_test_list.append(mae_est_sim_test)
            mae_est_sim_ad_list.append(mae_est_sim_ad)
            print("8_Age_Error_for_Shifted_MRIs_onGAP")
            plot_mae_on_gap(wandb, model, test_loader, ad_loader, opts, age_estimator)
            # --------------------------------------------------------------------------------------

            # PCA VISUALIZATION LATENT SPACE
            print("9_Latent_Trajectory_Visualization_PCA")
            _, pca_model = plot_latent_space(wandb, model,train_loader, test_loader, ad_loader, opts, label="09/Latent PCA space all dataset")
            print("9_PCA All Layer")
            _, pca_model = plot_latent_space_full(wandb, model,train_loader, test_loader, ad_loader, opts, label="09_full/PCA all dataset")
            # --------------------------------------------------------------------------------------

            # AGE REGRESSOR 3D-age ON SIMULATED SHIFTED MRI
            print("10_test_age_regressor")
            preds, gts, mae = test_age_3D_regressor_loader(opts, age_3D_regressor, test_loader)
            print(f"mae: {mae}")
            mae2 = test_age_3D_regressor_model(opts, model, age_3D_regressor, test_loader)
            print("mae con moldello: ", mae2)
            mae3 = test_age_3D_regressor_shift(opts, model, age_3D_regressor, test_loader, delta=[1,2,3,5,7])
            print("mae con shift: ", mae3)
            mae3 = test_age_3D_regressor_shift(opts, model, age_3D_regressor, ad_loader, delta=[1,2,3,5,7])
            print("mae con shift AD: ", mae3)
            #
            # 1 - Regressore sui dati normali + trend di esso
            # 2 - Regressore su dati shiftati + trend 2 + trend 1
            # 3 - Regressore su dati shiftati AD + trend 3 + trend 2 + trend 1
            # 
            # 4 - Regressore su dati shiftati 0-2 + trend 2 + trend 1
            # 5 - Regressore su dati shiftati 2-6 + trend 2 + trend 1
            # 6 - Regressore su dati shiftati 6-15 + trend 2 + trend 1
            # 
            # 7 - Regressore su dati shiftati AD 0-2 + trend 3 + trend 2 + trend 1
            # 8 - Regressore su dati shiftati AD 2-6 + trend 3 + trend 2 + trend 1
            # 9 - Regressore su dati shiftati AD 6-15 + trend 3 + trend 2 + trend 1
            # 
            trend_1 = print_mae(wandb, opts, model, age_3D_regressor, test_loader, prefix="10-1 test not shifted/")
            print_mae_shifted(wandb, opts, model, age_3D_regressor, test_loader, prefix="10 test/",line=trend_1)
            print_mae_shifted(wandb, opts, model, age_3D_regressor, ad_loader, prefix="10 ad/",line=trend_1)

            print_all_graph(wandb, opts, model, age_3D_regressor, test_loader, ad_loader, prefix="10 all/")
            # --------------------------------------------------------------------------------------
        if opts.just_test is False:
            save_file = os.path.join(save_dir, "weights.pth")
            save_model(model, optimizer, None, None, opts, epoch, save_file)
        else:
            print("Finished testing")
    
    # grafici 3
    plot_rec_loss_h_a(rec_loss_test_list, rec_loss_test_ad_list, epochs_list, writer, opts)
    # grafici 8
    plot_graph_double_value(wandb, opts, listX=epochs_list, listY_1=mae_est_sim_test_list, listY_2=mae_est_sim_ad_list, xLabel="Epochs", yLabel="MAE", title="08/Age Estimation Simulator MAE")

if __name__ == '__main__':
    main()
