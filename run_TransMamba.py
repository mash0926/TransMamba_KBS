import argparse
import os
import random
import sys
import time

import numpy as np
import torch
from data_factory.data_loader import data_dict
from model.TransMamba_Solver import TransMamba_Solver
from utils.utils import Logger


def main(configs):
    random.seed(configs.seed)
    torch.manual_seed(configs.seed)
    np.random.seed(configs.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(configs.seed)

    solver = TransMamba_Solver(configs)
    setting = ('_psh{}_psl{}_ws{}_dm{}_hd{}_el{}_{}_{}_ar{}_{}_rv{}_seed{}'.format(
        '-'.join(map(str, configs.patch_size_high)), '-'.join(map(str, configs.patch_size_low)),
        configs.win_size, configs.d_model, configs.n_heads, configs.e_layers, configs.coarse_aug,
        configs.freq_loss, configs.aug_rate, configs.loss_fuc, configs.revin, configs.seed))

    if configs.mode == 'train':
        solver.train(setting)
    elif configs.mode == 'test':
        return solver.test(setting)


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_epochs', type=int, default=5, help='train epochs')
    parser.add_argument('--dropout', type=float, default=.1, help='dropout')
    parser.add_argument('--lr', type=float, default=1e-4, help='optimizer learning rate')
    parser.add_argument('--loss_fuc', type=str, default='MSE', help='loss function', choices=['MAE', 'MSE'])
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')

    parser.add_argument('--n_heads', type=int, default=1, help='multi head attention')
    parser.add_argument('--e_layers', type=int, default=1, help='num of encoder layers')

    parser.add_argument('--show_params', type=int, default=1)
    parser.add_argument('--aug_rate', type=float, default=0.1, help='Proportion of perturbed time points')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size of train input data')
    parser.add_argument('--model_save_path', type=str, default='checkpoints')
    parser.add_argument('--patch_size_high', type=int, nargs='+', default=[3, 5])
    parser.add_argument('--patch_size_low', type=int, nargs='+', default=[6, 10])
    parser.add_argument('--d_model', type=int, default=64, help='Embedded representation')
    parser.add_argument('--dataset', type=str, default='PSM', choices=sorted(data_dict))
    parser.add_argument('--channel', type=int, default=25)
    parser.add_argument('--win_size', type=int, default=90, help='sliding window size')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])
    parser.add_argument('--anomaly_ratio', type=float, default=1)

    parser.add_argument('--coarse_aug', type=str.lower, default='ma', choices=['ma', 'db4'])
    parser.add_argument('--freq_loss', type=str.lower, default='mse', choices=['mse', 'l1'])
    parser.add_argument('--data_path', type=str, default='dataset')
    parser.add_argument('--seed', type=int, default=2024)

    config = parser.parse_args(args)
    if min(config.win_size, config.batch_size, config.num_epochs, config.n_heads, config.e_layers,
           config.d_model, config.channel, config.patience) < 1:
        parser.error('Model dimensions, batch size, epochs and patience must be positive.')
    if config.d_model % 2 or config.d_model % config.n_heads:
        parser.error('d_model must be even and divisible by n_heads.')
    if not 0 <= config.aug_rate <= 1 or not 0 < config.anomaly_ratio < 100:
        parser.error('Expected an augmentation fraction in [0, 1] and a threshold percentage in (0, 100).')
    if any(p <= 0 or config.win_size % p for p in config.patch_size_high + config.patch_size_low):
        parser.error('Every patch size must divide win_size.')
    return config


if __name__ == '__main__':
    config = parse_args()
    os.makedirs('result', exist_ok=True)
    sys.stdout = Logger(os.path.join('result', config.dataset + '.log'))
    print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()))
    print('================ Hyperparameters ===============')
    for k, v in sorted(vars(config).items()):
        print('{}: {}'.format(k, v))
    main(config)
