import torch
import torch.nn as nn
from einops import rearrange

from .TransMambaLayer import PatchAttention, TemporalLayer, FrequencyMamba
from .embed import DataEmbedding
from .RevIN import RevIN


class Temporal_Encoder(nn.Module):
    def __init__(self, Temporal_layers):
        super(Temporal_Encoder, self).__init__()
        self.temporal_attn_layers = nn.ModuleList(Temporal_layers)

    def forward(self, x_patch, patch_size, attn_mask=None):
        attention_list = []
        for temporal_layer in self.temporal_attn_layers:
            patch_attention = (
                temporal_layer(x_patch, patch_size, attn_mask=attn_mask))
            attention_list.append(patch_attention)

        return attention_list


class TransMamba(nn.Module):
    def __init__(self, config, output_attention=True):
        super(TransMamba, self).__init__()

        self.config = config
        self.patch_size_high = config.patch_size_high
        self.patch_size_low = config.patch_size_low
        self.aug_rate = config.aug_rate
        self.channel = config.channel
        self.win_size = config.win_size
        self.output_attention = output_attention
        if self.config.revin == 1:
            self.revin_layer = RevIN(self.config.channel, affine=False)

        self.embedding_high_patch = nn.ModuleList()
        self.embedding_low_patch = nn.ModuleList()

        for patch_size_high in self.patch_size_high:
            self.embedding_high_patch.append(DataEmbedding(self.win_size // patch_size_high, config.d_model, dropout=config.dropout))

        for patch_size_low in self.patch_size_low:
            self.embedding_low_patch.append(DataEmbedding(self.win_size // patch_size_low, config.d_model, dropout=config.dropout))

        self.fusion_high = nn.Parameter(torch.zeros(len(self.patch_size_high)))
        self.fusion_low = nn.Parameter(torch.zeros(len(self.patch_size_low)))

        self.tem_encoder = Temporal_Encoder([
            TemporalLayer(
                PatchAttention(win_size=config.win_size,
                               channel=config.channel,
                               patch_sizes=self.patch_size_high + self.patch_size_low,
                               n_heads=config.n_heads,
                               attention_dropout=config.dropout),
                d_model=config.d_model,
                n_heads=config.n_heads)
            for _ in range(config.e_layers)
        ])
        self.fre_encoder = FrequencyMamba(config)

    def patch_attention(self, x, patch_sizes, embeddings, fusion):
        weights = torch.softmax(fusion, dim=0)
        attention = []
        for i, patch_size in enumerate(patch_sizes):
            x_patch = rearrange(x, 'b c (n p) -> (b c) p n', p=patch_size)
            x_patch = embeddings[i](x_patch)
            attention.append(self.tem_encoder(x_patch, patch_size))

        return [sum(w * a for w, a in zip(weights, layer)) for layer in zip(*attention)]

    def forward(self, x):
        if self.config.revin == 1:
            x = self.revin_layer(x, 'norm')

        x_reshape = x.permute(0, 2, 1)
        high_attention_mean = self.patch_attention(x_reshape, self.patch_size_high,
                                                   self.embedding_high_patch, self.fusion_high)
        low_attention_mean = self.patch_attention(x_reshape, self.patch_size_low,
                                                  self.embedding_low_patch, self.fusion_low)

        output, loss_cl, recon_loss_f = self.fre_encoder(x)
        if self.config.revin == 1:
            output = self.revin_layer(output, 'denorm')

        return high_attention_mean, low_attention_mean, output, loss_cl, recon_loss_f
