import inspect
import os
import time
from itertools import chain

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm

from data_factory.data_loader import get_loader_segment
from model.TransMamba import TransMamba
from utils.utils import EarlyStopping, adjustment


def my_kl_loss(p, q):
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def adjust_learning_rate(optimizer, epoch, lr_):
    lr = lr_ * (0.5 ** (epoch - 1))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def normalize_attention(attention):
    return attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def consistency_loss(high_attention, low_attention):
    high_loss = low_loss = 0.0
    for high, low in zip(high_attention, low_attention):
        low = normalize_attention(low)
        high_loss += my_kl_loss(high, low.detach()).mean() + my_kl_loss(low.detach(), high).mean()
        low_loss += my_kl_loss(low, high.detach()).mean() + my_kl_loss(high.detach(), low).mean()

    high_loss = high_loss / len(high_attention)
    low_loss = low_loss / len(low_attention)
    return low_loss - high_loss, high_loss.detach()


class TransMamba_Solver(object):
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.criterion = nn.L1Loss() if config.loss_fuc == 'MAE' else nn.MSELoss()
        self.build_model()

        if config.mode == 'train':
            self.train_loader = self.get_loader('train')
            self.vali_loader = self.get_loader('val')
        else:
            self.train_loader = self.get_loader('train_score')
            self.thre_loader = self.get_loader('thre')

    def get_loader(self, mode):
        dataset = self.config.dataset
        if dataset in ('global', 'contextual', 'shapelet', 'seasonal', 'trend'):
            path = os.path.join(self.config.data_path, 'synthetic_datasets', dataset + '_anomaly')
        else:
            path = os.path.join(self.config.data_path, dataset)
        loader = get_loader_segment(path, batch_size=self.config.batch_size,
                                    win_size=self.config.win_size, mode=mode, dataset=dataset)
        if loader.dataset.data.shape[1] != self.config.channel:
            raise ValueError(f'{dataset} has {loader.dataset.data.shape[1]} channels, got {self.config.channel}.')
        return loader

    def build_model(self):
        self.model = TransMamba(self.config).to(self.device)
        if self.config.mode == 'train':
            params_T = chain(self.model.embedding_high_patch.parameters(),
                             self.model.embedding_low_patch.parameters(),
                             self.model.tem_encoder.parameters(),
                             [self.model.fusion_high, self.model.fusion_low])
            self.optimizer_T = torch.optim.Adam(params_T, lr=self.config.lr)
            self.optimizer_F = torch.optim.Adam(self.model.fre_encoder.parameters(), lr=self.config.lr / 2)

        if self.config.show_params == 1:
            nParams = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print('Number of trainable parameters:', nParams)

    def get_loss(self, inputs):
        high_attention, low_attention, outputs, loss_cl, recon_loss_f = self.model(inputs)
        loss_T, discrepancy = consistency_loss(high_attention, low_attention)
        recon_loss_t = self.criterion(inputs, outputs)
        loss_F = recon_loss_t + recon_loss_f + loss_cl
        return loss_T, loss_F, discrepancy

    @torch.no_grad()
    def vali(self, vali_loader):
        self.model.eval()
        loss_1 = loss_2 = discrepancy = 0.0
        count = 0
        with torch.random.fork_rng():
            torch.manual_seed(self.config.seed)
            for input_data, _ in vali_loader:
                inputs = input_data.float().to(self.device)
                loss_T, loss_F, con_dis = self.get_loss(inputs)
                batch = inputs.size(0)
                loss_1 += loss_T.item() * batch
                loss_2 += loss_F.item() * batch
                discrepancy += con_dis.item() * batch
                count += batch

        vali_loss1, vali_loss2 = loss_1 / count, loss_2 / count
        print(f'Validation loss: {vali_loss1 + vali_loss2:.6f}, ConDis: {discrepancy / count:.6f}')
        return vali_loss1, vali_loss2

    def train(self, setting):
        print('====================  Train  ====================')
        path = self.config.model_save_path
        early_stopping = EarlyStopping(setting, patience=self.config.patience, verbose=True,
                                       dataset_name=self.config.dataset)
        for epoch in range(self.config.num_epochs):
            epoch_time = time.time()
            self.model.train()
            for input_data, _ in tqdm(self.train_loader, leave=False):
                inputs = input_data.float().to(self.device)
                self.optimizer_T.zero_grad(set_to_none=True)
                self.optimizer_F.zero_grad(set_to_none=True)
                loss_T, loss_F, _ = self.get_loss(inputs)
                if not torch.isfinite(loss_T + loss_F):
                    raise FloatingPointError('Non-finite training loss.')

                loss_T.backward()
                loss_F.backward()
                self.optimizer_T.step()
                self.optimizer_F.step()

            print('Epoch: {0}, Cost time: {1:.3f}s'.format(epoch + 1, time.time() - epoch_time))
            vali_loss1, vali_loss2 = self.vali(self.vali_loader)
            vali_loss = vali_loss1 + vali_loss2
            if not np.isfinite(vali_loss):
                raise FloatingPointError('Non-finite validation loss.')
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                break

            adjust_learning_rate(self.optimizer_T, epoch + 1, self.config.lr)
            adjust_learning_rate(self.optimizer_F, epoch + 1, self.config.lr / 2)

    @torch.no_grad()
    def get_score(self, loader):
        self.model.eval()
        temperature = 50
        attens_energy = []
        for input_data, _ in tqdm(loader, leave=False):
            inputs = input_data.float().to(self.device)
            high_attention, low_attention, outputs, _, _ = self.model(inputs)
            recon_score = torch.softmax(torch.mean((inputs - outputs) ** 2, dim=-1), dim=-1)
            high_loss = low_loss = 0.0
            for high, low in zip(high_attention, low_attention):
                norm_low_attention = normalize_attention(low)
                high_loss += my_kl_loss(high, norm_low_attention) * temperature
                low_loss += my_kl_loss(norm_low_attention, high) * temperature

            sim_dis = torch.softmax(-high_loss - low_loss, dim=-1)
            score = sim_dis + recon_score
            attens_energy.append(score.cpu().numpy())

        energy = np.concatenate(attens_energy, axis=0)
        tail = len(loader.dataset.data) % self.config.win_size
        if tail:
            return np.concatenate([energy[:-1].reshape(-1), energy[-1, -tail:]])
        return energy.reshape(-1)

    def test(self, setting):
        print('====================  Test  ====================')
        dataset = self.config.dataset
        filename = os.path.join(self.config.model_save_path, dataset, dataset + setting + '_checkpoint.pth')
        kwargs = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
        state = torch.load(filename, map_location=self.device, **kwargs)
        self.model.load_state_dict(state)

        train_energy = self.get_score(self.train_loader)
        test_energy = self.get_score(self.thre_loader)
        combined_energy = np.concatenate([train_energy, test_energy])
        if not np.isfinite(combined_energy).all():
            raise FloatingPointError('Non-finite anomaly scores.')
        thresh = np.percentile(combined_energy, 100 - self.config.anomaly_ratio)
        pred = (test_energy > thresh).astype(int)
        gt = self.thre_loader.dataset.test_labels.astype(int)
        gt, pred = adjustment(gt, pred)
        precision, recall, f_score, _ = precision_recall_fscore_support(gt, pred, average='binary', zero_division=0)
        print('P: {:.2%}, R: {:.2%}, F1: {:.2%}'.format(precision, recall, f_score))
        return precision, recall, f_score
