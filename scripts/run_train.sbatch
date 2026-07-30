#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --exclude=landonia25,damnii07,damnii08,damnii09,damnii10,damnii11,damnii12,opencast,herman
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/train_%j.log

cd /home/s2799210/llm_projects/FineTuning
python3 src/train.py
