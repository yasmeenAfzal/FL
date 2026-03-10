#!/bin/bash

#SBATCH --job-name=cifar10--dynamic-org-0.5-iid-FI-EMP
#SBATCH --account=afzya097
#SBATCH --partition=aoraki_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20GB
#SBATCH --time=48:00:00

#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
module load cuda
###############################################
# Activate conda (project-installed miniconda)
###############################################
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1

conda activate heterofl
export CUDA_VISIBLE_DEVICES=0
###############################################
# Run HeteroFL
###############################################
/projects/sciences/computing/afzya097/my_data/HeteroFL-updated-v3/src

python train_classifier_fed.py \
  --data_name CIFAR10 \
  --model_name resnet18 \
  --control_name 1_10_1.0_iid_dynamic_b10_bn_1_1 \
  --uniform_model_rate 0.5 \
  --use_true_fisher False
  
