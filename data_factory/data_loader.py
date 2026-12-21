import os
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch.utils.data import DataLoader, Dataset


class SegLoader(Dataset):
    scaler_type = StandardScaler

    def __init__(self, data_path, win_size, step, mode='train'):
        self.data_path = data_path
        self.mode = mode
        self.win_size = win_size
        self.step = step
        self.scaler = self.scaler_type()
        self.test_labels = None

        data = np.nan_to_num(self.read_data('train').astype(np.float32, copy=False))
        split = int(len(data) * 0.8)
        self.scaler.fit(data[:split])
        if mode in ('train', 'train_score'):
            self.train = self.scaler.transform(data[:split])
            self.data = self.train
        elif mode == 'val':
            self.val = self.scaler.transform(data[split:])
            self.data = self.val
        elif mode in ('test', 'thre'):
            test_data = np.nan_to_num(self.read_data('test').astype(np.float32, copy=False))
            self.test = self.scaler.transform(test_data)
            self.test_labels = self.test_labels.reshape(-1)
            if len(self.test) != len(self.test_labels) or not np.isin(self.test_labels, [0, 1]).all():
                raise ValueError('Expected one binary label per test observation.')
            self.data = self.test
        else:
            raise ValueError('Unknown mode: ' + mode)

        if len(self.data) < self.win_size:
            raise ValueError(f'{mode} split is shorter than the window size.')
        self.scoring = mode in ('train_score', 'thre')

    def read_data(self, split):
        if split == 'test':
            self.test_labels = np.load(os.path.join(self.data_path, self.name + '_test_label.npy'))
        return np.load(os.path.join(self.data_path, self.name + '_' + split + '.npy'))

    def __len__(self):
        if self.scoring:
            return (len(self.data) + self.win_size - 1) // self.win_size
        return (len(self.data) - self.win_size) // self.step + 1

    def __getitem__(self, index):
        if self.scoring:
            start = min(index * self.win_size, len(self.data) - self.win_size)
        else:
            start = index * self.step
        end = start + self.win_size
        label = self.test_labels[start:end] if self.test_labels is not None else 0
        return self.data[start:end], label


class PSMSegLoader(SegLoader):
    prefix = ''

    def read_data(self, split):
        if split == 'test':
            file = os.path.join(self.data_path, self.prefix + 'test_label.csv')
            self.test_labels = pd.read_csv(file).values[:, 1:]
        file = os.path.join(self.data_path, self.prefix + split + '.csv')
        return pd.read_csv(file).values[:, 1:]


class MSLSegLoader(SegLoader):
    name = 'MSL'


class SMAPSegLoader(SegLoader):
    name = 'SMAP'


class SMDSegLoader(SegLoader):
    name = 'SMD'


class SWaTSegLoader(PSMSegLoader):
    prefix = 'SWaT_'
    scaler_type = MinMaxScaler

    def read_data(self, split):
        data = super().read_data(split)
        expected = 475200 if split == 'train' else 449919
        if len(data) != expected:
            warnings.warn(f'SWaT {split} has {len(data)} observations. Table 1 uses {expected}.')
        return data


class GlobalSegLoader(SegLoader):
    scaler_type = MinMaxScaler

    def read_data(self, split):
        data = pd.read_csv(os.path.join(self.data_path, split + '.csv'))
        if split == 'test':
            self.test_labels = data.pop('label').values
        return data.values


class ContexSegLoader(GlobalSegLoader):
    pass


class SeasonSegLoader(GlobalSegLoader):
    pass


class ShapeSegLoader(GlobalSegLoader):
    pass


class TrendSegLoader(GlobalSegLoader):
    pass


data_dict = {
    'PSM': PSMSegLoader, 'MSL': MSLSegLoader, 'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader, 'SWaT': SWaTSegLoader, 'global': GlobalSegLoader,
    'contextual': ContexSegLoader, 'seasonal': SeasonSegLoader,
    'shapelet': ShapeSegLoader, 'trend': TrendSegLoader
}


def get_loader_segment(data_path, batch_size, win_size=100, step=1, mode='train', dataset='PSM'):
    dataset = data_dict[dataset](data_path, win_size, step, mode)
    if mode in ('train', 'val') and (len(dataset) < 2 or batch_size < 2):
        raise ValueError('Contrastive learning requires at least two windows per batch.')

    data_loader = DataLoader(dataset=dataset,
                             batch_size=batch_size,
                             shuffle=mode == 'train',
                             num_workers=0,
                             drop_last=mode in ('train', 'val') and len(dataset) % batch_size == 1)
    return data_loader
