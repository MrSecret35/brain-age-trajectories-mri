#!/bin/bash

# === CONFIGURAZIONE ===
USERNAME="gmecca"             
IMAGE_NAME="aging-trajectories"
TAG="latest" 
WANDB_API_KEY="la_tua_chiave_wandb" 

# === PATH ===
DOCKERFILE="Dockerfile"             # Cambia se il Dockerfile ha un nome diverso
SCRIPT_PATH="main_unet.py"               # Entry point del tuo progetto

# === ARGOMENTI TRAINING ===
RUN_NAME="${USERNAME}-${IMAGE_NAME}-run"
DATA_DIR="/data/adni"
ENCODER="resnet34"
MODEL="unet"
EPOCHS=150
BATCH_SIZE=128
TRIAL=42


# === LANCIA JOB  ===
submit eidos-service.di.unito.it/${USERNAME}/${IMAGE_NAME}:${TAG}

submit --name aging-trajectories eidos-service.di.unito.it/gmecca/aging-trajectories:latest main_unet.py --data_dir=/shared/neuroimaging/cat12vbm --epochs=1 --save_dir=/scratch/aging-trajectories-mri/output --batch_size=32


submit --name aging-trajectories \
eidos-service.di.unito.it/gmecca/aging-trajectories:latest main_unet.py \
--data_dir=/shared/neuroimaging/cat12vbm \
--epochs=300 --batch_size=32 --save_dir=/scratch/aging-trajectories-mri/output \
--l1 1 --l2 0 --l3 0 --l4 0 --l5 0

submit --name aging-trajectories \
eidos-service.di.unito.it/gmecca/aging-trajectories:latest main_unet.py \
--data_dir=/shared/neuroimaging/cat12vbm \
--epochs=1 --batch_size=4 --save_dir=/scratch/aging-trajectories-mri/output \
--l1 1 --l2 0 --l3 0 --l4 0 --l5 0


 
