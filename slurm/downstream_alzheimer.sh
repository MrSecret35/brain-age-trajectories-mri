#!/bin/bash

#SBATCH --account=IscrB_HyGenAI
#SBATCH --job-name=traj-tf-alzheimer
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=1:00:00
#SBATCH --output=logs/slurm/traj-tf-alzheimer-%j.out # output file name
#SBATCH --error=logs/slurm/traj-tf-alzheimer-%j.err  # error file name

ROOT=$FAST/cbarbano/workspace/aging-trajectories-mri
SRC=$ROOT/src
DATA_DIR=$FAST/data/cat12vbm

module purge
module load python/3.10.8--gcc--8.5.0
source $HOME/envs/neuroimaging/bin/activate

# Usage:
# sbatch slurm/downstream_alzheimer.sh <method>
method=$1
echo "Using method: $method"

cd $SRC

WANDB_MODE=disabled PYTHONUNBUFFERED=1 python3 -m downstreams.alzheimer_transfer \
    --weights ../output/bigmri_models \
    --method "$method"