"""Decoupled selective fusion module (DSFM).

Extracted from the authors' training implementation.
Tensor operations, parameter names, and initialization are preserved.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

def kernel_size(in_channel):
    """Compute kernel size for one dimension convolution in eca-net"""
    k = int((math.log2(in_channel) + 1) // 2)
    if k % 2 == 0:
        return k + 1
    else:
        return k

class Select_Half_Max(nn.Module):

    def __init__(self):
        super(Select_Half_Max, self).__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        good_choose = []
        bad_choose = []
        for mode, mode_n in [('max', C // 2)]:
            good_idxs = self.select_ano_index(x, mode, mode_n)
            bad_idxs = self.select_ano_index(x, mode, mode_n, False)
            good_choose.append(torch.gather(x, dim=1, index=good_idxs.view((B, mode_n, 1, 1)).repeat(1, 1, H, W)))
            bad_choose.append(torch.gather(x, dim=1, index=bad_idxs.view((B, mode_n, 1, 1)).repeat(1, 1, H, W)))
        residual_good = torch.cat(good_choose, dim=1)
        residual_bad = torch.cat(bad_choose, dim=1)
        return [residual_bad, residual_good]

    @torch.no_grad()
    def select_ano_index(self, residual, mode, k, largest=True):
        B, C, W, H = residual.size()
        residual = residual.view((B, C, W * H))
        if mode == 'max':
            residual, _ = torch.max(residual, dim=-1)
        elif mode == 'mean':
            residual = torch.mean(residual, dim=-1)
        else:
            raise ValueError('mode must in [max,mean]')
        _, idxs = torch.topk(residual, dim=1, largest=largest, k=k, sorted=True)
        return idxs

class DSFM(nn.Module):
    """Decoupled selective fusion module (DSFM)."""

    def __init__(self, in_channel):
        super().__init__()
        self.c1 = in_channel
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.k = kernel_size(max(*in_channel))
        self.channel_conv1 = nn.Conv1d(4, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv2 = nn.Conv1d(4, 1, kernel_size=self.k, padding=self.k // 2)
        self.spatial_conv1 = nn.Conv2d(4, 1, kernel_size=7, padding=3)
        self.spatial_conv2 = nn.Conv2d(4, 1, kernel_size=7, padding=3)
        self.softmax = nn.Softmax(0)
        self.con11 = nn.Conv2d(in_channel[0], in_channel[1], kernel_size=3, padding=1, bias=False, groups=in_channel[0])
        self.conv_1_2 = nn.Conv2d(in_channel[0] // 2, in_channel[0] // 2, kernel_size=3, padding=1, groups=in_channel[0] // 2)
        self.Select_Half_Max = Select_Half_Max()
        self.sigma = nn.Parameter(1e-05 * torch.ones((1, in_channel[0] // 2, 1, 1)), requires_grad=True)

    def feat_decompose(self, x):
        x = self.conv_1_2(x)
        x_d = F.adaptive_avg_pool2d(x, output_size=1)
        x = x + self.sigma * (x - x_d)
        return x

    def forward(self, x, log=None, module_name=None, img_name=None):
        t1 = x[0]
        t2 = x[1]
        t2 = self.con11(t2)
        t2_g = self.Select_Half_Max(t2)
        t2_bad = t2_g[0]
        t2_good = self.feat_decompose(t2_g[1])
        t2 = torch.cat([t2_bad, t2_good], dim=1)
        t1_channel_avg_pool = self.avg_pool(t1)
        t1_channel_max_pool = self.max_pool(t1)
        t2_channel_avg_pool = self.avg_pool(t2)
        t2_channel_max_pool = self.max_pool(t2)
        channel_pool = torch.cat([t1_channel_avg_pool, t1_channel_max_pool, t2_channel_avg_pool, t2_channel_max_pool], dim=2).squeeze(-1).transpose(1, 2)
        t1_channel_attention = self.channel_conv1(channel_pool)
        t2_channel_attention = self.channel_conv2(channel_pool)
        channel_stack = torch.stack([t1_channel_attention, t2_channel_attention], dim=0)
        channel_stack = self.softmax(channel_stack).transpose(-1, -2).unsqueeze(-1)
        t1_spatial_avg_pool = torch.mean(t1, dim=1, keepdim=True)
        t1_spatial_max_pool = torch.max(t1, dim=1, keepdim=True)[0]
        t2_spatial_avg_pool = torch.mean(t2, dim=1, keepdim=True)
        t2_spatial_max_pool = torch.max(t2, dim=1, keepdim=True)[0]
        spatial_pool = torch.cat([t1_spatial_avg_pool, t1_spatial_max_pool, t2_spatial_avg_pool, t2_spatial_max_pool], dim=1)
        t1_spatial_attention = self.spatial_conv1(spatial_pool)
        t2_spatial_attention = self.spatial_conv2(spatial_pool)
        spatial_stack = torch.stack([t1_spatial_attention, t2_spatial_attention], dim=0)
        spatial_stack = self.softmax(spatial_stack)
        stack_attention = channel_stack + spatial_stack + 1
        fuse = stack_attention[0] * t1 + stack_attention[1] * t2
        return fuse

# Original class name retained for source-level integration.
TFAM_select_max_1_Gavg_3_dw3 = DSFM

__all__ = ["DSFM"]
