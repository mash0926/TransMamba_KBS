#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0

python -u run_TransMamba.py \
--d_model 64 \
--n_heads 1 \
--dataset SMAP \
--channel 25 \
--win_size 90 \
--patch_size_high 3 5 \
--patch_size_low 6 10 \
--batch_size 128 \
--num_epochs 5 \
--lr 1e-4 \
--aug_rate 0.10 \
--coarse_aug db4 \
--freq_loss l1 \
--mode train "$@"

python -u run_TransMamba.py \
--anomaly_ratio 0.7 \
--d_model 64 \
--n_heads 1 \
--dataset SMAP \
--channel 25 \
--win_size 90 \
--patch_size_high 3 5 \
--patch_size_low 6 10 \
--batch_size 128 \
--aug_rate 0.10 \
--coarse_aug db4 \
--freq_loss l1 \
--mode test "$@"
