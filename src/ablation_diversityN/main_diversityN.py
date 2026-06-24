"""
Normalized evaluation under a fixed compute budget.

We fix compute C = batch_size * total_steps, vary data pool size N,
then evaluate via linear probe and report metrics vs diversity ratio D = N/C.
"""

from datetime import datetime
import sys
import os

# Add root directory to path FIRST, before other local imports
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_path)

import hydra
from omegaconf import DictConfig, OmegaConf
import csv
import math
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt

# Now import local modules after path is set
from utils.loss import TimeReconstructionLoss
from ablation_diversityN.trainer_diversityN import Trainer_DiversityN
from dataset_pretrain.pretraining_data_loader import PretrainingDataset
from utils.helper import set_seed, make_N_ladder_from_fractions
WINDOW_SECONDS = 30.0

@hydra.main(config_path="conf_diversity", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print("Starting Normalized Evaluation with Fixed Compute Budget")
    OmegaConf.set_struct(cfg, False)
    cfg.hydra = OmegaConf.create({"run": {"dir": None}, "output_subdir": None})

    # norm_cfg = _cfg_get(cfg, "normalized_eval", None)
    # if _cfg_get(norm_cfg, "batch_size", None) is not None:
    #     cfg.training.batch_size = int(norm_cfg.batch_size)
    # else:
    #     cfg.training.batch_size = 64

    print(OmegaConf.to_yaml(cfg))
    set_seed(cfg.seed) 

    if cfg.method.name != "step_up":
        print("Skipping non-step_up method")
        return

    # Route outputs into model/dataset subdir for clarity
    cfg.output_dir = os.path.join(cfg.output_dir, cfg.model.name, cfg.dataset.name)
    os.makedirs(cfg.output_dir, exist_ok=True)

    pretrain_dataset = PretrainingDataset(
        dataset_dir=cfg.dataset["pretrain_datasets_dir"],
        transform=None,
    )
    total_samples = len(pretrain_dataset)
    total_hours = samples_to_hours(total_samples)
    print(f"Total dataset: {total_samples} samples, {total_hours:.2f} hours")

    compute_steps, compute_budget, compute_hours = resolve_compute_budget(cfg, total_samples)
    run_id = make_run_id(cfg, compute_steps, compute_budget)

    print("\n" + "="*70)
    print("NORMALIZED EVAL SETUP")
    print("="*70)
    print(f"Fixed compute budget C: {compute_steps:,} steps × {cfg.training.batch_size} batch")
    print(f"                      = {compute_budget:,} samples (~{compute_hours:.2f}h)")
    print(f"\nFor each pool size N:")
    print(f"  - Same compute: exactly {compute_steps:,} training steps")
    print(f"  - Variable epochs: E = C/N (small N → many epochs, large N → few epochs)")
    print(f"  - Diversity ratio: D = N/C (measures unique data per compute)")
    print("="*70 + "\n")
   
    results_csv = os.path.join(cfg.output_dir, f"normalized_eval_{run_id}_{cfg.dataset.compute_N}.csv")
    results = run_normalized_eval(
        cfg,
        pretrain_dataset,
        total_samples,
        compute_steps,
        compute_budget,
        live_results_csv=True,
        results_csv=results_csv,
    )

    if cfg.save_csv:
        save_results_csv(results_csv, results)
        print(f"Saved normalized eval results to {results_csv}")
    if cfg.plot_csv:
        plot_png = os.path.join(cfg.output_dir, f"normalized_eval__{run_id}_{cfg.dataset.compute_N}.png")  
        plot_from_csv(results_csv,cfg.dataset.num_classes, plot_png) 


    # if _cfg_get(norm_cfg, "plot", True):
    #     plot_normalized_eval(cfg, results)


def run_normalized_eval(
    cfg,
    pretrain_dataset,
    total_samples,
    compute_steps,
    compute_budget,
    live_results_csv=None,
    results_csv=None,
    ):

    results = []
    total_samples = len(pretrain_dataset)
    
    samples_needed_list = [cfg.dataset.compute_N]

    for requested_samples in samples_needed_list:
        samples_needed = max(1, min(requested_samples, total_samples)) #handles the case when due to log hours created is more than total samples available
        actual_hours = samples_to_hours(samples_needed)

        #we fetch required number of samples from the shuffled index order
        perN_seed = int(cfg.data_seed) * 1_000_003 + int(total_samples) 
        rng = np.random.default_rng(perN_seed)
        subset_indices = rng.choice(total_samples, size=samples_needed, replace=False)
        chunk_dataset = Subset(pretrain_dataset, subset_indices)

        print(
            f"\nNormalized Eval: N={samples_needed} samples "
            f"(~{actual_hours:.2f}h), fixed steps={compute_steps}"
        )

        set_seed(cfg.seed)
        trainer = Trainer_DiversityN(cfg, chunk_dataset, compute_steps)
        last_metrics, best_metrics = trainer.train()

        results.append(
            {
                "dataset": cfg.dataset.name,
                "model": cfg.model.name,
                "method": cfg.method.name,
                "data_seed": cfg.data_seed,
                "model_seed": cfg.seed,
                "experiment": "normalized_eval",
                "data_hours": actual_hours,
                "num_samples": samples_needed,
                "batch_size": cfg.training.batch_size,
                "compute_steps": compute_steps,
                "compute_budget": compute_budget,        
                "last_acc": last_metrics.get("acc", 0),
                "last_roc_auc": last_metrics.get("roc_auc", ""),
                "last_pr_auc": last_metrics.get("pr_auc", ""),
                "last_kappa": last_metrics.get("kappa", ""),
                "last_f1": last_metrics.get("f1", ""),
                "best_acc": best_metrics.get("acc", 0),
                "best_roc_auc": best_metrics.get("roc_auc", ""),
                "best_pr_auc": best_metrics.get("pr_auc", ""),
                "best_kappa": best_metrics.get("kappa", ""),
                "best_f1": best_metrics.get("f1", ""),
            }
        )

        if live_results_csv:
            save_results_csv(results_csv, results)
            print(f"Updated live results at {results_csv}")

        del trainer
        torch.cuda.empty_cache()

    return results


def save_results_csv(results_csv, results):
    if not results:
        print("No results to save.")
        return
    
    os.makedirs(os.path.dirname(results_csv), exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(results_csv, "w", newline="") as f:  
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {len(results)} rows to {results_csv}")
    

def make_run_id(cfg, compute_steps, compute_budget) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return (
        f"{ts}"
        f"__C-{compute_budget}_S-{compute_steps}_B-{cfg.training.batch_size}"
        f"__ds-{cfg.data_seed}_ms-{cfg.seed}_compute_N-{cfg.dataset.compute_N}"
    )


def plot_from_csv(csv_path: str, num_classes: int, out_png: str):
    import pandas as pd
    df = pd.read_csv(csv_path)

    # Convert metrics to numeric (coerce invalid to NaN)
    for c in ["last_acc","best_acc","last_pr_auc","best_pr_auc","last_kappa","best_kappa","last_roc_auc","best_roc_auc"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("num_samples")
    x = df["num_samples"].to_numpy()

    # Choose metrics available
    metrics = []
    if num_classes == 2:
        if "last_acc" in df.columns and "best_acc" in df.columns:
            metrics.append(("acc","Accuracy"))
        if "last_pr_auc" in df.columns and "best_pr_auc" in df.columns:
            metrics.append(("pr_auc","PR AUC"))
        if "last_roc_auc" in df.columns and "best_roc_auc" in df.columns:
            # ROC AUC may be NaN for multiclass depending on your evaluator
            metrics.append(("roc_auc","ROC AUC"))
    else:
        if "last_acc" in df.columns and "best_acc" in df.columns:
            metrics.append(("acc","Accuracy"))
        if "last_f1" in df.columns and "best_f1" in df.columns:
            metrics.append(("f1","F1"))
        if "last_kappa" in df.columns and "best_kappa" in df.columns:
            metrics.append(("kappa","Cohen's Kappa"))

    fig, axs = plt.subplots(1, len(metrics), figsize=(6*len(metrics), 4.8))
    if len(metrics) == 1:
        axs = [axs]

    for ax, (m, label) in zip(axs, metrics):
        ax.plot(x, df[f"last_{m}"], marker="o", linewidth=2, label=f"last_{m}")
        ax.plot(x, df[f"best_{m}"], marker="o", linewidth=2, label=f"best_{m}")
        ax.set_xscale("log")
        ax.set_xlabel("N (num_samples)")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {out_png}")


def samples_to_hours(num_samples: int, window_seconds: float = WINDOW_SECONDS) -> float:
    return (num_samples * window_seconds) / 3600.0


def hours_to_samples(hours: float, window_seconds: float = WINDOW_SECONDS) -> int:
    return int(round(hours * 3600.0 / window_seconds))


def _cfg_get(cfg_obj, key, default=None):
    if cfg_obj is None:
        return default
    try:
        return cfg_obj.get(key, default)
    except AttributeError:
        return default


def resolve_data_hours_list(cfg, total_hours: float):
    norm_cfg = _cfg_get(cfg, "normalized_eval", None)
    data_hours_list = _cfg_get(norm_cfg, "data_hours_list", None)
    if data_hours_list:
        return [float(h) for h in data_hours_list]

    min_hours = float(_cfg_get(norm_cfg, "min_data_hours", 1.0))
    base = float(_cfg_get(norm_cfg, "log_base", 2.0))

    hours = []
    h = min_hours
    while h <= total_hours:
        hours.append(float(h))
        h *= base

    if not hours:
        return [float(total_hours)]

    if total_hours > hours[-1]:
        hours.append(float(total_hours))

    return hours


def resolve_compute_budget(cfg, total_samples: int):
    """
    Determine the fixed compute budget C for normalized evaluation.
    
    The key insight: C should be based on a "reference" training run
    (e.g., 5 epochs on the full dataset), NOT on the varying subset size N.
    C = N*E where E is the number of epochs on the full dataset.
    S= C / batch_size
    we intend to vary N and E accordingly, keeping C fixed.
    Args:
        cfg: Hydra config
        total_samples: FULL dataset size (used only for auto-calculation)
    
    Returns:
        (compute_steps, compute_budget, compute_hours): The fixed budget C
    """
    batch_size = int(cfg.training.batch_size)
    window_seconds = float(WINDOW_SECONDS)

    compute_steps = None
    compute_budget = None
    compute_hours = None

    
    # Get reference epochs (how many epochs on FULL data defines our compute budget)
    spt_epochs = OmegaConf.select(cfg, "dataset.method.spt_epochs", default=None)
    if spt_epochs is None:
        spt_epochs = OmegaConf.select(cfg, "method.spt_epochs", default=1)
    
    # Calculate based on FULL dataset as reference
    steps_per_epoch_full = int(math.ceil(total_samples / batch_size)) #it has been done this way to avoid a case when we have samples which are not correctly divisible by batch size
    compute_steps = int(spt_epochs * steps_per_epoch_full)
    compute_budget = compute_steps * batch_size
    
    print(
        f"Auto-calculated compute budget: for batch size of {batch_size} ,{spt_epochs} epochs on {total_samples} samples "
        f"= {compute_steps} steps"
    )

    if compute_steps <= 0:
        raise ValueError("Compute budget must be positive (compute_steps > 0)")

    compute_hours = samples_to_hours(int(compute_budget), window_seconds=window_seconds)
    
    print(
        f"Fixed compute budget C: {compute_steps} steps × {batch_size} batch "
        f"= {compute_budget:,} samples (~{compute_hours:.2f}h)"
    )
    
    return int(compute_steps), int(compute_budget), float(compute_hours)

if __name__ == "__main__":
    main()