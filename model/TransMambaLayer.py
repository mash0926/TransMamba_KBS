from importlib.util import find_spec
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from utils.utils import dual_augmentation

if find_spec('mamba_ssm') is None and find_spec('transmamba_mamba_ref') is not None:
    from transmamba_mamba_ref import Mamba
else:
    from mamba_ssm import Mamba


class PatchAttention(nn.Module):
    def __init__(self, win_size, channel, patch_sizes, n_heads, scale=None, attention_dropout=0.05):
        super(PatchAttention, self).__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)
        self.window_size = win_size
        self.channel = channel
        self.out_projection = nn.ParameterDict({
            str(p): nn.Parameter(4.0 * torch.eye(p).repeat(n_heads, 1))
            for p in sorted(set(patch_sizes))
        })

    def forward(self, queries_patch, keys_patch, patch_size, attn_mask=None):
        B, L, H, E = queries_patch.shape
        scale_patch = self.scale or 1. / sqrt(H * E)
        scores_patch = torch.einsum('blhe,bshe->bhls', queries_patch, keys_patch)
        attn_patch = self.dropout(torch.softmax(scale_patch * scores_patch, dim=-1))
        attn_patch = rearrange(attn_patch, 'b h l s -> b l (h s)')
        projection = torch.softmax(self.out_projection[str(patch_size)], dim=-1) / H
        patch_attention = torch.matmul(attn_patch, projection)
        patch_attention = reduce(patch_attention, '(b c) l s -> b l s', 'mean', c=self.channel)

        n = self.window_size // patch_size
        return patch_attention.unsqueeze(1).repeat(1, 1, n, n)


class TemporalLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None):
        super(TemporalLayer, self).__init__()
        d_keys = d_keys or (d_model // n_heads)
        self.inner_attention = attention
        self.n_heads = n_heads
        self.patch_query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.patch_key_projection = nn.Linear(d_model, d_keys * n_heads)

    def forward(self, x_patch, patch_size, attn_mask):
        H = self.n_heads
        B, L, M = x_patch.shape
        queries_patch = self.patch_query_projection(x_patch).view(B, L, H, -1)
        keys_patch = self.patch_key_projection(x_patch).view(B, L, H, -1)

        patch_attention = self.inner_attention(
            queries_patch, keys_patch,
            patch_size, attn_mask)

        return patch_attention


def fft_embed(x, fre_embed):
    x_f = torch.fft.rfft(x, dim=1)
    x_f_cat = torch.cat((x_f.real, x_f.imag), dim=-1)
    emb_x = fre_embed(x_f_cat)
    return x_f, emb_x


def loss_NTXent(z_anc, z_pos):
    batch_size = z_anc.size(0)
    if batch_size < 2:
        raise ValueError('Contrastive learning requires at least two samples.')
    T = 0.5
    x1 = F.normalize(z_anc.flatten(1), dim=1)
    x2 = F.normalize(z_pos.flatten(1), dim=1)
    pos_sim = (x1 * x2).sum(dim=1) / T
    sim_matrix = torch.matmul(x1, x1.t()) / T
    sim_matrix = sim_matrix.masked_fill(torch.eye(batch_size, device=x1.device, dtype=torch.bool), -torch.inf)
    return (torch.logsumexp(sim_matrix, dim=1) - pos_sim).mean()


class FrequencyMamba(nn.Module):
    def __init__(self, config):
        super(FrequencyMamba, self).__init__()
        self.config = config
        self.MSE = nn.MSELoss()
        self.MAE = nn.L1Loss(reduction='sum')
        self.fre_embed = nn.Linear(config.channel * 2, config.d_model)
        self.encoder = Mamba(d_model=config.d_model)
        self.get_r = nn.Linear(config.d_model, config.channel)
        self.get_i = nn.Linear(config.d_model, config.channel)

    def forward(self, x):
        x_f, emb_x = fft_embed(x, self.fre_embed)
        enc_out = self.encoder(emb_x)
        real = self.get_r(enc_out)
        imag = self.get_i(enc_out)
        output_f = torch.view_as_complex(torch.stack((real, imag), dim=-1))
        output = torch.fft.irfft(output_f, n=self.config.win_size, dim=1)

        loss_cl = x.new_zeros(())
        recon_loss_f = x.new_zeros(())
        if self.config.mode == 'train':
            x_fine, x_coarse = dual_augmentation(x, self.config.aug_rate, self.config.coarse_aug)
            _, emb_x_coarse = fft_embed(x_coarse, self.fre_embed)
            _, emb_x_fine = fft_embed(x_fine, self.fre_embed)
            enc_out_coarse = self.encoder(emb_x_coarse)
            enc_out_fine = self.encoder(emb_x_fine)
            loss_coarse_cl = loss_NTXent(enc_out, enc_out_coarse)
            loss_fine_cl = loss_NTXent(enc_out, enc_out_fine)
            loss_cl = (loss_coarse_cl + loss_fine_cl) / 2

            if self.config.freq_loss == 'l1':
                recon_loss_f = (self.MAE(x_f.real, real) + self.MAE(x_f.imag, imag)) / x.size(0)
            else:
                recon_loss_f = self.MSE(x_f.real, real) + self.MSE(x_f.imag, imag)

        return output, loss_cl, recon_loss_f
