#!/bin/bash

#SBATCH --account=IscrB_HyGenAI
#SBATCH --job-name=trajectories-unet
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=24:00:00
#SBATCH --array=0-84
#SBATCH --output=logs/slurm/unet-train-%A-%a.out # output file name
#SBATCH --error=logs/slurm/unet-train-%A-%a.err  # error file name

ROOT=$FAST/cbarbano/workspace/aging-trajectories-mri
SRC=$ROOT/src
DATA_DIR=$FAST/data/cat12vbm

PARAMS_PROG=${1:-$ROOT/slurm/gen_unet_train_params.py}
echo "Reading parameters from $PARAMS_PROG"
mapfile -t PARAMS < <(python3 "$PARAMS_PROG")

TOT_PARAMS=${#PARAMS[@]}
JOB_PARAMS=${PARAMS[$SLURM_ARRAY_TASK_ID]}
echo "Job params: $JOB_PARAMS"
read -r -a JOB_PARAMS <<< "$JOB_PARAMS"

echo "Total params: $TOT_PARAMS"
echo "Current run ($SLURM_ARRAY_TASK_ID) parameters: " "${JOB_PARAMS[@]}"

module purge
module load python/3.10.8--gcc--8.5.0
source $HOME/envs/neuroimaging/bin/activate

WANDB_MODE=offline PYTHONUNBUFFERED=1 python3 $SRC/main_unet.py \
    --data_dir $DATA_DIR \
    --save_dir $ROOT/output \
    --batch_size=10 --epochs=300 --test_freq 25 \
    --encoder resnet18 --model unet \
    --optimizer=adam \
    --lr=0.0001 --lr_decay=step --lr_decay_rate=0.1 --lr_decay_step=100 \
    --weight_decay=5e-05 \
    --n_splits 5 \
    --restore \
    --dataset adni \
    --bottleneck 1 \
    "${JOB_PARAMS[@]}"