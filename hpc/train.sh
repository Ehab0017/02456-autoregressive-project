#!/bin/sh
#BSUB -q gpuv100
#BSUB -J train
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 0:30
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/train.out
#BSUB -e hpc/logs/train.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

#set -eu
#cd "$(dirname "$0")/.."
source hpc/env.sh   # uv on the PATH, caches off the home quota

# Your training command, e.g.:
# uv run python train.py

uv run python sample_cfg.py --family HPr --w 0 1 2 3 5 10 20 50 --num 256
