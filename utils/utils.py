import os
import sys
import warnings

import numpy as np
import pywt
import torch
import torch.nn as nn


class EarlyStopping:
    def __init__(self, setting, patience=15, verbose=True, dataset_name='', delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.dataset = dataset_name
        self.setting = setting

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):

        save_path = os.path.join(path, str(self.dataset))
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        if isinstance(model, nn.DataParallel):
            model = model.module
        filename = os.path.join(save_path, self.dataset + self.setting + '_checkpoint.pth')
        torch.save(model.state_dict(), filename)
        self.val_loss_min = val_loss


def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, -1, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


class Logger(object):
    def __init__(self, filename='default.log', add_flag=True, stream=sys.stdout):
        self.terminal = stream
        self.filename = filename
        self.add_flag = add_flag

    def write(self, message):
        if self.add_flag:
            with open(self.filename, 'a+') as log:
                self.terminal.write(message)
                log.write(message)
        else:
            with open(self.filename, 'w') as log:
                self.terminal.write(message)
                log.write(message)

    def flush(self):
        self.terminal.flush()


class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x



def fine_data_augmentation(x, rate):
    B, W, C = x.shape
    size = round(rate * W)
    if size == 0:
        return x

    x_fine = x.clone()
    mask_size = size // 3
    seg_size = size // 3 if size >= 6 else 0
    point_size = size - mask_size - seg_size
    batch = torch.arange(B, device=x.device)[:, None]
    available = torch.rand(B, W, device=x.device)

    if mask_size:
        starts = torch.randint(W - mask_size - seg_size + 1, (B, 2), device=x.device)
        first, second = starts.sort(dim=1).values.split(1, dim=1)
        mask_first = starts[:, :1] <= starts[:, 1:]
        mask_start = torch.where(mask_first, first, second + seg_size)
        mask_idx = mask_start + torch.arange(mask_size, device=x.device)
        available[batch, mask_idx] = -1
        x_fine[batch, mask_idx] = 0

        if seg_size:
            seg_start = torch.where(mask_first, second + mask_size, first)
            offset = torch.arange(seg_size, device=x.device)
            seg_idx = seg_start + offset
            shift = torch.randint(1, seg_size, (B, 1), device=x.device)
            perm_idx = seg_start + (offset + shift) % seg_size
            available[batch, seg_idx] = -1
            x_fine[batch, seg_idx] = x[batch, perm_idx]

    point_idx = available.topk(point_size, dim=1).indices
    x_fine[batch, point_idx] += torch.randn_like(x[batch, point_idx])
    return x_fine


def coarse_data_augmentation(x, choice='ma', kernel_size=3, stride=1, level=4, threshold_factor=0.12):
    if choice == 'ma':
        return moving_avg(kernel_size, stride)(x)
    if choice != 'db4':
        raise ValueError('Unknown coarse augmentation: ' + choice)

    signal = x.detach().cpu().numpy()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Level value of .* is too high.*')
        coeffs = pywt.wavedec(signal, 'db4', level=level, axis=1)
    threshold = threshold_factor * np.max(np.abs(coeffs[-1]), axis=1, keepdims=True)
    coeffs_denoised = [np.sign(c) * np.maximum(np.abs(c) - threshold, 0) for c in coeffs]
    denoised_x = pywt.waverec(coeffs_denoised, 'db4', axis=1)
    return torch.from_numpy(denoised_x[:, :x.size(1), :]).to(x)


def dual_augmentation(x, aug_rate=0.1, coarse_aug='ma'):
    x_fine = fine_data_augmentation(x, aug_rate)
    x_coarse = coarse_data_augmentation(x, choice=coarse_aug)
    return x_fine, x_coarse
