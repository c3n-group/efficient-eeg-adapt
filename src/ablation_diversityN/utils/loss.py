import torch
import torch.nn as nn
from utils.helper import time_psd_recon_loss

class DualReconstructionLoss(nn.Module):
    def __init__(self, fs=200, psd_weight=0.5, use_log1p=True, aggregate_patches=1, reduction='mean'):
        super().__init__()
        self.fs = fs
        self.psd_weight = psd_weight
        self.use_log1p = use_log1p
        self.aggregate_patches = aggregate_patches
        self.reduction = reduction

    def forward(self, y, x, mask=None):
        total_loss = time_psd_recon_loss(
            y, x, mask=mask, fs=self.fs,
            psd_weight=self.psd_weight,
            use_log1p=self.use_log1p,
            aggregate_patches=self.aggregate_patches,
            reduction=self.reduction
        )
        return total_loss
    
class TimeReconstructionLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.mse_loss = nn.MSELoss(reduction=reduction)

    def forward(self, y, x, mask=None):
        if mask is not None:
            y = y[mask == 1]
            x = x[mask == 1]
        return self.mse_loss(y, x)