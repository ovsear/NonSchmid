#!/bin/sh -l
# FILENAME:  Python example

#SBATCH -A mat210034
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --time=24:00:00
#SBATCH --job-name LSR_Test


module load anaconda
conda activate /home/x-yao1/.conda/envs/2021.05-py38/test3_10


mpirun -np 128 python LSR.py

