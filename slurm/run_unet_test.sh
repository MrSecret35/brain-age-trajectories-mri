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
#SBATCH --time=1:00:00
#SBATCH --array=1-5
#SBATCH --output=logs/slurm/unet-test-%A-%a.out # output file name
#SBATCH --error=logs/slurm/unet-test-%A-%a.err  # error file name

ROOT=$FAST/cbarbano/workspace/aging-trajectories-mri
SRC=$ROOT/src
DATA_DIR=$FAST/data/cat12vbm

module purge
module load python/3.10.8--gcc--8.5.0
source $HOME/envs/neuroimaging/bin/activate

PROG=${1:-$SRC/test_unet.py}
OFFSET_IDX=$(( SLURM_ARRAY_TASK_ID + 1))

WANDB_MODE=offline PYTHONUNBUFFERED=1 python3 $PROG \
    --data_dir $DATA_DIR \
    --weights "${!OFFSET_IDX}"
