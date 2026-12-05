"""Spatial backbone for the temporal Transformer."""

import torch
from torch import nn
from torch.nn import functional as F
class FireField(nn.Module):
    def __init__(self, width, active):
        super().__init__()
        self.register_buffer("active", torch.as_tensor(active))
        self.project = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.15),
                                     nn.Linear(64, 32))
        self.local = nn.Sequential(nn.Conv2d(33, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                                   nn.Conv2d(32, 32, 3, padding=1))
        self.coarse = nn.Sequential(nn.Conv2d(33, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                                    nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.SiLU())
        self.output = nn.Sequential(nn.Conv2d(96, 32, 1), nn.SiLU(), nn.Dropout2d(0.2), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        local = self.project(x)
        dense = local.new_zeros((len(x), 33, *self.active.shape))
        dense[:, :32, self.active] = local.transpose(1, 2)
        dense[:, 32, self.active] = 1
        middle = self.local(dense)
        coarse = F.interpolate(self.coarse(dense), size=dense.shape[-2:], mode="bilinear", align_corners=False)
        hidden = torch.cat((dense[:, :32], middle, coarse), dim=1)
        return self.output(hidden)[:, 0, self.active]
