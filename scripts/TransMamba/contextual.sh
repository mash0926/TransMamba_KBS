#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0

python -u run_TransMamba.py \
--d_model 64 \
--n_heads 1 \
--dataset contextual \
--channel 5 \
--win_size 120 \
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
--anomaly_ratio 0.5 \
--d_model 64 \
--n_heads 1 \
--dataset contextual \
--channel 5 \
--win_size 120 \
--patch_size_high 3 5 \
--patch_size_low 6 10 \
--batch_size 128 \
--aug_rate 0.10 \
--coarse_aug db4 \
--freq_loss l1 \
--mode test "$@"
