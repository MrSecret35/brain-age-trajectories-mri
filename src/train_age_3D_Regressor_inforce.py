import math
import os
import torch
import torch.nn.functional as F
import torch.utils.data
import models
import losses
import time
import torch.utils.tensorboard
import models


from types import SimpleNamespace
from torch import nn

from util import  ensure_dir, save_model
from util import warmup_learning_rate, adjust_learning_rate


def parse_arguments():
    opts = SimpleNamespace()

    # Misc
    opts.device = 'cuda'
    opts.print_freq = 10
    opts.trial = 0
    opts.save_dir = 'output'
    opts.save_freq = 50
    opts.data_dir = '/data'
    opts.amp = True
    opts.clip_grad = False

    # Model
    opts.model = 'resnet18'

    # Optimizer
    opts.epochs = 300
    opts.batch_size = 8
    opts.lr = 1e-4
    opts.lr_decay = 'step'
    opts.lr_decay_rate = 0.9
    opts.lr_decay_epochs = "700,800,900"
    opts.lr_decay_step = 10
    opts.warm = False
    opts.optimizer = 'adam'
    opts.momentum = 0.9
    opts.weight_decay = 5e-5

    # Data
    opts.train_all = True
    opts.tf = 'none'  # data augmentation
    
    # Loss 
    opts.method = 'supcon'
    opts.kernel = 'none'
    opts.delta_reduction = 'sum'
    opts.temp = 0.1
    opts.alpha = 1.
    opts.sigma = 1
    opts.n_views = 2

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

    if opts.method == 'supcon':
        opts.label = 'bin'
    else:
        opts.label = 'cont'

    if opts.method == 'supcon' and opts.kernel is not None:
        exit(0)
    
    if opts.method != 'supcon' and opts.kernel is None:
        exit(1)
    
    if opts.model == 'densenet121':
        opts.n_views = 1
        
    return opts

def load_model(opts, model_name):
    if 'resnet' in model_name:
        model = models.SupConResNet(model_name, feat_dim=128)
    elif 'alexnet' in model_name:
        model = models.SupConAlexNet(feat_dim=128)
    elif 'densenet121' in model_name:
        model = models.SupConDenseNet(feat_dim=128)
    
    else:
        raise ValueError("Unknown model", model_name)

    if opts.device == 'cuda' and torch.cuda.device_count() > 1:
        print(f"Using multiple CUDA devices ({torch.cuda.device_count()})")
        model = torch.nn.DataParallel(model)
    model = model.to(opts.device)

    def gaussian_kernel(x):
        x = x - x.T
        return torch.exp(-(x**2) / (2*(opts.sigma**2))) / (math.sqrt(2*torch.pi)*opts.sigma)
    
    def rbf(x):
        x = x - x.T
        return torch.exp(-(x**2)/(2*(opts.sigma**2)))
    
    def cauchy(x):
        x = x - x.T
        return  1. / (opts.sigma*(x**2) + 1)

    kernels = {
        'none': None,
        'cauchy': cauchy,
        'gaussian': gaussian_kernel,
        'rbf': rbf
    }

    infonce = losses.KernelizedSupCon(method=opts.method, temperature=opts.temp, 
                                      kernel=kernels[opts.kernel], delta_reduction=opts.delta_reduction)
    infonce = infonce.to(opts.device)

    
    return model, infonce

def load_optimizer(model, opts):
    if opts.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=opts.lr, 
                                    momentum=opts.momentum,
                                    weight_decay=opts.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=opts.lr, weight_decay=opts.weight_decay)

    return optimizer

def train(train_loader, model, infonce, optimizer, opts, epoch):
    scaler = torch.cuda.amp.GradScaler() if opts.amp else None
    model.train()

    t1 = time.time()
    for idx, (images, labels, _) in enumerate(train_loader):

        images = torch.cat(images, dim=0).to(opts.device)
        bsz = labels.shape[0]

        warmup_learning_rate(opts, epoch, idx, len(train_loader), optimizer)

        with torch.cuda.amp.autocast(scaler is not None):
            projected = model(images)
            projected = torch.split(projected, [bsz]*opts.n_views, dim=0)
            projected = torch.cat([f.unsqueeze(1) for f in projected], dim=1)
            running_loss = infonce(projected, labels.to(opts.device))
        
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
        
        t1 = time.time()

def train_age_3D_Regressor(train_loader, model, save_dir):
    print("******** train_age_3D_Regressor start! ********")

    opts = parse_arguments()

    opts.save_dir = save_dir
    opts.model= model

    model, infonce = load_model(opts, opts.model)
    optimizer = load_optimizer(model, opts)

    model_name = opts.model
    if opts.warm: model_name = f"{model_name}_warm"
    if opts.amp:  model_name = f"{model_name}_amp"

    method_name = opts.method
    if opts.method == 'threshold': method_name = f"{method_name}_reduction_{opts.delta_reduction}"

    optimizer_name = opts.optimizer
    if opts.clip_grad: optimizer_name = f"{optimizer_name}_clipgrad"

    kernel_name = opts.kernel
    if opts.kernel == "gaussian" or opts.kernel == 'rbf': kernel_name = f"{kernel_name}_sigma{opts.sigma}"
    elif opts.kernel == 'cauchy': kernel_name = f"{kernel_name}_gamma{opts.sigma}"

    save_dir = os.path.join(opts.save_dir)
    ensure_dir(save_dir)

    for epoch in range(1, opts.epochs + 1):
        print(f"train_age_3D_Regressor epoch: {epoch}")
        adjust_learning_rate(opts, optimizer, epoch)
        train(train_loader, model, infonce, optimizer, opts, epoch)

    print("******** train_age_3D_Regressor finish! ********")
    save_file = os.path.join(save_dir, "weights.pth")
    save_model(model, optimizer, None, None, opts, epoch, save_file)