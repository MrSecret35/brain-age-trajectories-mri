import datetime
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data
import argparse
import models
import losses
import time
import wandb
import torch.utils.tensorboard

from types import SimpleNamespace
from torchvision import transforms
from util import AverageMeter, MAE, ensure_dir, set_seed, arg2bool, save_model
from util import warmup_learning_rate, adjust_learning_rate
from util import compute_age_mae, compute_site_ba
from data import FeatureExtractor, OpenBHB, bin_age
from data.transforms import Crop, Pad, Cutout

def parse_arguments():
    opts = SimpleNamespace()

    opts.device='cuda'
    opts.print_freq=10
    opts.trial=0
    opts.save_dir='output'
    opts.save_freq=50

    #Data
    opts.data_dir='/data'
    opts.batch_size=8

    opts.epochs=300
    opts.lr=0.1
    opts.lr_decay='cosine'
    opts.lr_decay_rate=0.1
    opts.lr_decay_epochs="700,800,900"
    opts.lr_decay_step=None

    opts.warm=False
    opts.optimizer='sgd'
    opts.momentum=0.9
    opts.weight_decay=1e-4

    opts.model='resnet18'
    opts.method='mae'
    
    opts.train_all=False
    opts.tf='none'  # data augmentation

    opts.amp=True

    if opts.batch_size > 256:
        print("Forcing warm")
        opts.warm = True
    
    if opts.lr_decay_step is not None:
        opts.lr_decay_epochs = list(range(opts.lr_decay_step, opts.epochs, opts.lr_decay_step))
        print(f"Computed decay epochs based on step ({opts.lr_decay_step}):", opts.lr_decay_epochs)
    else:
        iterations = opts.lr_decay_epochs.split(',')
        opts.lr_decay_epochs = list([])
        for it in iterations:
            opts.lr_decay_epochs.append(int(it))

    if opts.warm:
        opts.warmup_from = 0.01
        opts.warm_epochs = 10
        if opts.lr_decay == 'cosine':
            eta_min = opts.lr * (opts.lr_decay_rate ** 3)
            opts.warmup_to = eta_min + (opts.lr - eta_min) * (
                    1 + math.cos(math.pi * opts.warm_epochs / opts.epochs)) / 2
        else:
            opts.milestones = [int(s) for s in opts.lr_decay_epochs.split(',')]
            opts.warmup_to = opts.lr

    return opts

def get_transforms(opts):
    selector = FeatureExtractor("vbm")
    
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
    
    T_pre = transforms.Lambda(lambda x: selector.transform(x))
    T_train = transforms.Compose([
        T_pre,
        aug,
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    T_test = transforms.Compose([
        T_pre,
        transforms.Lambda(lambda x: torch.from_numpy(x).float()),
        transforms.Normalize(mean=0.0, std=1.0)
    ])

    return T_train, T_test

def load_model(model, device, method='mae'):
    if 'resnet' in model:
        model = models.SupRegResNet(model)
    
    elif 'alexnet' in model:
        model = models.SupRegAlexNet()
    
    elif 'densenet121' in model:
        model = models.SupRegDenseNet()
    
    else:
        raise ValueError("Unknown model", model)

    if device == 'cuda' and torch.cuda.device_count() > 1:
        print(f"Using multiple CUDA devices ({torch.cuda.device_count()})")
        model = torch.nn.DataParallel(model)
    model = model.to(device)
    
    methods = {
        'mae': F.l1_loss,
        'mse': F.mse_loss
    }
    regression_loss = methods[method]

    return model, regression_loss

def load_optimizer(model, opts):
    if opts.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=opts.lr, 
                                    momentum=opts.momentum,
                                    weight_decay=opts.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=opts.lr, weight_decay=opts.weight_decay)

    return optimizer

def train(train_loader, model, criterion, optimizer, opts, epoch):
    loss = AverageMeter()
    mae = MAE()
    
    batch_time = AverageMeter()
    data_time = AverageMeter()

    scaler = torch.cuda.amp.GradScaler() if opts.amp else None
    model.train()
    loss_fn = torch.nn.L1Loss()  # o MSE / SmoothL1

    t1 = time.time()
    for idx, (images, age_labels, _, participant_labels, _, _) in enumerate(train_loader):
        data_time.update(time.time() - t1)

        shape = images.shape[2:]
        images = images.view(-1, *shape).to(opts.device)
        age_labels = age_labels.view(-1).to(opts.device)
        participant_labels = participant_labels.view(-1).to(opts.device)
        bsz = age_labels.shape[0]

        warmup_learning_rate(opts, epoch, idx, len(train_loader), optimizer)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(scaler is not None):
            feature = model(images)                                     # SupRegResNet: [V*B]; SupRegAlexNet: (ŷ, feats)
            y_hat = feature[0] if isinstance(feature, (tuple, list)) else feature  # [V*B] o [B]
            y_hat = y_hat.view_as(age_labels)                             # [B]
            loss  = loss_fn(y_hat, age_labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        t1 = time.time()

    return "ok"

def train_age_3D_Regressor(train_loader, model, save_dir):
    print("******** train_age_3D_Regressor start! ********")

    opts = parse_arguments()
    opts.save_dir = save_dir
    opts.model= model

    model, criterion = load_model(opts.model, opts.device)
    optimizer = load_optimizer(model, opts)

    save_dir = os.path.join(opts.save_dir)
    ensure_dir(save_dir)
    
    for epoch in range(1, opts.epochs + 1):
        print(f"train_age_3D_Regressor  - epoch: {epoch}")
        adjust_learning_rate(opts, optimizer, epoch)
        train(train_loader, model, criterion, optimizer, opts, epoch)

    
    print(f"train_age_3D_Regressor  - save file")
    save_file = os.path.join(save_dir, "weights.pth")
    save_model(model, optimizer, None, None, opts, epoch, save_file)
    print("******** train_age_3D_Regressor finish! ********")