import math
import os
import random
import signal

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm
import random
import wandb
import matplotlib.pyplot as plt
import torch.nn.functional as F
import csv

def _rfft_psd(x_time, fs: float):
    # x_time: [..., L]
    X = torch.fft.rfft(x_time, dim=-1, norm='forward')
    Pxx = torch.abs(X)**2      
    freqs = torch.fft.rfftfreq(x_time.shape[-1], d=1.0/fs).to(x_time.device)
    return Pxx, freqs

def _eeg_bands():
    # δ, θ, α, β, γ
    return [(0.5,4.0),(4.0,8.0),(8.0,13.0),(13.0,30.0),(30.0,45.0)]

def _band_power(Pxx, freqs):
    # Pxx: [..., F], freqs: [F] -> [..., 5]
    outs = []
    for lo, hi in _eeg_bands():
        idx = (freqs >= lo) & (freqs < hi)
        outs.append(Pxx[..., idx].mean(dim=-1) if idx.any() else Pxx[..., 0]*0)
    return torch.stack(outs, dim=-1)
    # if idx.any():
    #         outs.append(Pxx[..., idx].mean(dim=-1))
    #     else:
    #         # Create zeros with proper shape
    #         zero_shape = Pxx.shape[:-1]  # Remove frequency dimension
    #         outs.append(torch.zeros(zero_shape, device=Pxx.device, dtype=Pxx.dtype))
    # return torch.stack(outs, dim=-1)

def _moving_avg_over_p(x, k: int):
    # x: [B, C, P, Kb] -> moving average along P with kernel k
    if k <= 1: return x
    B, C, P, Kb = x.shape
    z = x.permute(0,1,3,2).contiguous().view(B*C*Kb, 1, P)            # [B*C*Kb,1,P]
    #handle odd shapes
    if k % 2 == 0:
        pad = (k//2 -1, k//2)
    else:
        pad = (k//2, k//2)

    z = F.avg_pool1d(F.pad(z, pad, mode='reflect'), k, stride=1)
    z = z.view(B, C, Kb, P).permute(0,1,3,2).contiguous()              # [B,C,P,Kb]
    return z

def time_psd_recon_loss(
    y, x, mask=None, *, fs: float = 200.0,
    psd_weight: float = 0.5, use_log1p: bool = True,
    aggregate_patches: int = 1, reduction: str = "mean"
):
    """
    Dual-domain reconstruction loss: time MSE + psd_weight * PSD MSE.

    Args:
        y, x: tensors of shape [B, C, P, L].
        mask: bool/byte tensor [B, C, P]; True/1 = masked positions to compare on.
              If None, compute over all patches.
        fs: sampling rate (Hz).
        psd_weight: lambda for PSD term.
        use_log1p: compare log1p(band_power) for scale-robustness.
        aggregate_patches: moving-average kernel along P before PSD comparison (e.g., 4).
        reduction: "mean" | "sum".

    Returns:
        total_loss, dict(time=..., psd=...)
    """
    assert y.shape == x.shape, "y and x must have same shape [B,C,P,L]"
    B, C, P, L = x.shape
    device = x.device

    if mask is None:
        mask = torch.ones((B, C, P), dtype=torch.bool, device=device)
    else:
        mask = mask.to(device).bool()

    # ---- Time-domain loss on masked patches
    x_masked = x[mask]        # [N, L]
    y_masked = y[mask]        # [N, L]
    loss_time = F.mse_loss(y_masked, x_masked, reduction=reduction)

    # ---- PSD loss (band-power) on masked patches
    # compute per-patch PSD for all patches first
    # reshape to merge B,C for vectorized FFT
    x_flat = x.view(B*C*P, L)
    y_flat = y.view(B*C*P, L)

    P_x, freqs = _rfft_psd(x_flat, fs)          # [B*C*P, F]
    P_y, _     = _rfft_psd(y_flat, fs)

    bp_x = _band_power(P_x, freqs).view(B, C, P, -1)   # [B,C,P,5]
    bp_y = _band_power(P_y, freqs).view(B, C, P, -1)   # [B,C,P,5]

    if aggregate_patches > 1:
        bp_x = _moving_avg_over_p(bp_x, aggregate_patches)
        bp_y = _moving_avg_over_p(bp_y, aggregate_patches)

    if use_log1p:
        bp_x = torch.log1p(bp_x)
        bp_y = torch.log1p(bp_y)

    bp_x_m = bp_x[mask]   # [N, 5]
    bp_y_m = bp_y[mask]

    loss_psd = F.mse_loss(bp_y_m, bp_x_m, reduction=reduction)

    total_loss = loss_time + psd_weight * loss_psd
    return total_loss


def generate_mask(bz, ch_num, patch_num, mask_ratio, device):
    mask = torch.zeros((bz, ch_num, patch_num), dtype=torch.long, device=device)
    mask = mask.bernoulli_(mask_ratio)
    return mask

def to_tensor(array):
    return torch.from_numpy(array).float()

def to_wandb_img(arr, name):
    # Normalize to 0-1 for visualization
    arr = arr.astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return wandb.Image(arr, caption=name)

def plot_eeg_recon(input_arr, output_arr, mask_arr=None, channels_to_plot=[0, 1, 2], patch_len=200):
    n_channels = len(channels_to_plot)
    fig, axes = plt.subplots(n_channels, 1, figsize=(12, 2 * n_channels), sharex=True)
    if n_channels == 1:
        axes = [axes]
    for i, ch in enumerate(channels_to_plot):
        inp = input_arr[ch].reshape(-1)    # concatenate patches
        out = output_arr[ch].reshape(-1)
        axes[i].plot(inp, label='Input', alpha=0.7)
        axes[i].plot(out, label='Output', alpha=0.7)
        axes[i].set_ylabel(f"Ch {ch}")
        if mask_arr is not None:
            mask_row = np.repeat(mask_arr[ch], patch_len)
            axes[i].fill_between(
                np.arange(len(inp)), min(inp), max(inp),
                where=mask_row == 1, color='red', alpha=0.15, label='Masked' if i == 0 else None
            )
    axes[0].legend()
    axes[-1].set_xlabel("Time (samples)")
    plt.tight_layout()
    return fig

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_results(cfg, last_metrics, best_metrics):
    # Save Results
    if cfg.save_csv:
        result_file = os.path.join(cfg.output_dir, "summary_results.csv")
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
        spt_epochs = cfg.dataset.method.spt_epochs if cfg.method.name == 'step_up' else 0
        # Prepare row
        row = {
            'model': cfg.model.name,
            'dataset': cfg.dataset.name,
            'method': cfg.method.name,
            'seed': cfg.seed,
            'spt_epochs': spt_epochs,
            # Last Epoch Metrics
            'last_acc': last_metrics.get('acc', ''),
            'last_roc_auc': last_metrics.get('roc_auc', ''),
            'last_pr_auc': last_metrics.get('pr_auc', ''),
            'last_kappa': last_metrics.get('kappa', ''),
            'last_f1': last_metrics.get('f1', ''),
            # Best Model Metrics
            'best_acc': best_metrics.get('acc', ''),
            'best_roc_auc': best_metrics.get('roc_auc', ''),
            'best_pr_auc': best_metrics.get('pr_auc', ''),
            'best_kappa': best_metrics.get('kappa', ''),
            'best_f1': best_metrics.get('f1', '')
        }
        
        # Simple append, no locking as requested
        file_exists = os.path.isfile(result_file)
        with open(result_file, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        
        print(f"Result saved to {result_file}")

def save_data_spt_results(cfg, last_metrics, best_metrics, checkpoint_data_hours=None):
    # Save Results
    if cfg.save_csv:
        result_file = os.path.join(cfg.output_dir, "summary_results.csv")
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
        
        # Prepare row
        row = {
            'model': cfg.model.name,
            'dataset': cfg.dataset.name,
            'method': cfg.method.name,
            'seed': cfg.seed,
            'checkpoint_data_hours': checkpoint_data_hours if checkpoint_data_hours is not None else '',
            # Last Epoch Metrics
            'last_acc': last_metrics.get('acc', ''),
            'last_roc_auc': last_metrics.get('roc_auc', ''),
            'last_pr_auc': last_metrics.get('pr_auc', ''),
            'last_kappa': last_metrics.get('kappa', ''),
            'last_f1': last_metrics.get('f1', ''),
            # Best Model Metrics
            'best_acc': best_metrics.get('acc', ''),
            'best_roc_auc': best_metrics.get('roc_auc', ''),
            'best_pr_auc': best_metrics.get('pr_auc', ''),
            'best_kappa': best_metrics.get('kappa', ''),
            'best_f1': best_metrics.get('f1', '')
        }
        
        # Simple append, no locking as requested
        file_exists = os.path.isfile(result_file)
        with open(result_file, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        
        print(f"Result saved to {result_file}")

def make_N_ladder_from_fractions(
    N_full: int,
    C: int,
    r_max: float = 20.0,
    fractions = (1.0, 0.75, 0.5, 0.4, 0.3, 0.25, 0.2),
    round_to: int = 32,
    ):
    """
    Choose N as fractions of the full pool, with a reuse cap.
    we use round_to to ensure the N values are multiples of the batch size for cleaner training steps, and to avoid very close N values that don't differ much in practice.
    """
    N_min = int(round(math.ceil(C / r_max)/round_to)*round_to)  # Round up to nearest multiple of round_to

    Ns = []
    for f in fractions:
        n = int(round((N_full * f) / round_to) * round_to)
        n = max(n, N_min)
        n = min(n, N_full)
        Ns.append(n)

    Ns.append(N_full)
    Ns = sorted(set(Ns))
    return Ns

if __name__ == '__main__':
    a = generate_mask(192, 32, 15, mask_ratio=0.5, device=None)
    print(a)