# Ultralytics YOLO, AGPL-3.0 license (original source-file notice).
"""Multi-frequency structural guidance module (MFSG).

Extracted from the authors' training implementation.
Tensor operations, parameter names, and initialization are preserved.
"""

import torch
from torch import nn

class EdgeAwareSpatial(nn.Module):

    def __init__(self):
        super().__init__()
        self.sobel_x = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        self.sobel_x.weight.data = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32)
        self.sobel_y = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        self.sobel_y.weight.data = torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=torch.float32)

    def forward(self, x):
        edge_x = self.sobel_x(x.mean(dim=1, keepdim=True))
        edge_y = self.sobel_y(x.mean(dim=1, keepdim=True))
        edge = (edge_x ** 2 + edge_y ** 2).sqrt()
        return edge

class MFSG(nn.Module):
    """Multi-frequency structural guidance module (MFSG)."""

    def __init__(self, c1, min_reduction=8):
        super().__init__()
        self.pool1 = nn.AdaptiveMaxPool2d(1)
        self.pool2 = nn.AdaptiveMaxPool2d(2)
        self.pool4 = nn.AdaptiveMaxPool2d(4)
        reduction = max(min_reduction, c1 // 16)
        self.mlp = nn.Sequential(nn.Conv2d(c1 * 3, reduction, 1), nn.ReLU(), nn.Conv2d(reduction, c1, 1), nn.Sigmoid())
        self.edge = EdgeAwareSpatial()
        self.spatial_conv = nn.Sequential(nn.Conv2d(3, 128, 1, padding=0), nn.BatchNorm2d(128), nn.SiLU(), nn.Conv2d(128, 32, 1, padding=0, groups=32), nn.SiLU(), nn.Conv2d(32, 16, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(16, 1, kernel_size=1), nn.Sigmoid())

    def forward(self, x):
        b, c = x.shape[:2]
        feat1 = self.pool1(x).view(b, c, 1, 1)
        feat2 = self.pool2(x).flatten(2).mean(-1).view(b, c, 1, 1)
        feat4 = self.pool4(x).flatten(2).mean(-1).view(b, c, 1, 1)
        feats = torch.cat([feat1, feat2, feat4], dim=1)
        channel_weights = self.mlp(feats)
        x1 = x * channel_weights
        edge_map = self.edge(x)
        avg_out = x.mean(1, keepdim=True)
        max_out = x.max(1, keepdim=True).values
        spatial_weights = self.spatial_conv(torch.cat([avg_out, max_out, edge_map], dim=1))
        x2 = x * spatial_weights
        return x1 + x2

# Original class name retained for source-level integration.
PDPAMS = MFSG

__all__ = ["MFSG"]
