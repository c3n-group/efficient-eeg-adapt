"""
Patient diversity evaluation under a fixed compute budget.

We fix compute C = batch_size * total_steps, vary patient count P,
then evaluate via linear probe and report metrics vs patient diversity.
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
from ablation_diversityP.trainer_diversityP import Trainer_DiversityP
from dataset_pretrain.pretraining_data_loader import PretrainingDataset
from ablation_diversityP.compute_P import get_experiment_subset, get_stratified_segments
from ablation_diversityP.utils.helper import set_seed

WINDOW_SECONDS = 30.0

@hydra.main(config_path="confP", config_name="configP", version_base=None)
def main(cfg: DictConfig):
    print("Starting Patient Diversity Evaluation with Fixed Compute Budget")
    OmegaConf.set_struct(cfg, False)
    cfg.hydra = OmegaConf.create({"run": {"dir": None}, "output_subdir": None})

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
    print("PATIENT DIVERSITY EVAL SETUP")
    print("="*70)
    print(f"Fixed compute budget C: {compute_steps:,} steps * {cfg.training.batch_size} batch")
    print(f"                      = {compute_budget:,} samples (~{compute_hours:.2f}h)")
    print(f"\nFor each patient count P:")
    print(f"  - Same compute: exactly {compute_steps:,} training steps")
    print(f"  - Variable W (segments per patient): W = N/P")
    print(f"  - Fixed total samples N across different P values")
    print("="*70 + "\n")
   
    results_csv = os.path.join(cfg.output_dir, f"patient_diversity_{run_id}_P{cfg.dataset.compute_P}.csv")
    
    # Skip run if results already exist
    if os.path.exists(results_csv):
        print(f"Results file already exists. Skipping run:\n{results_csv}")
        return
    
    results = run_patient_diversity_eval(
        cfg,
        pretrain_dataset,
        cfg.dataset.compute_N,
        compute_steps,
        compute_budget,
        live_results_csv=True,
        results_csv=results_csv,
    )

    if cfg.save_csv:
        save_results_csv(results_csv, results)
        print(f"Saved patient diversity results to {results_csv}")
    if cfg.plot_csv:
        plot_png = os.path.join(cfg.output_dir, f"patient_diversity_{run_id}_P{cfg.dataset.compute_P}.png")  
        plot_from_csv(results_csv, cfg.dataset.num_classes, plot_png) 


def run_patient_diversity_eval(
    cfg,
    pretrain_dataset,
    N_samples,
    compute_steps,
    compute_budget,
    live_results_csv=None,
    results_csv=None,
    ):

    results = []
    
    # Get patient diversity subsets using compute_P function
    # This returns a dict mapping P -> list of segment keys
    if cfg.dataset.name == 'chbmit':
        diversity_dataset_dict = get_experiment_subset(cfg, N=N_samples)
    elif cfg.dataset.name == 'tuab' or cfg.dataset.name == 'tuev':
        diversity_dataset_dict = get_stratified_segments(cfg)
    else:
        print(f"Dataset {cfg.dataset.name} not supported for patient diversity evaluation yet")
    
    # If compute_P is specified in config, only run that specific P value
    # if hasattr(cfg.dataset, 'compute_P') and cfg.dataset.compute_P is not None:
    #     P_values = [cfg.dataset.compute_P]
    #     print(f"Running single P value: {cfg.dataset.compute_P}")
    # else:
    #     # Otherwise run all P values returned by get_experiment_subset
    #     P_values = sorted(diversity_dataset_dict.keys(), reverse=True)
    #     print(f"Running all P values: {P_values}")

    for win in diversity_dataset_dict.keys():       
        segment_keys = diversity_dataset_dict[win]
        samples_needed = len(segment_keys)
        actual_hours = samples_to_hours(samples_needed)
        
        print(f"\n{'='*70}")
        print(f"Patient Diversity Eval: P={win} patients, N={samples_needed} samples (~{actual_hours:.2f}h)")
        print(f"Fixed compute steps: {compute_steps}")
        print(f"{'='*70}\n")

        # Create subset using the selected segment keys
        # We need to map segment keys to indices in the pretrain_dataset
        key_to_idx = {pretrain_dataset.keys[i]: i for i in range(len(pretrain_dataset))}
        subset_indices = [key_to_idx[key] for key in segment_keys if key in key_to_idx]
        
        if len(subset_indices) != len(segment_keys):
            print(f"Warning: Could not find all segment keys. Found {len(subset_indices)}/{len(segment_keys)}")
        
        chunk_dataset = Subset(pretrain_dataset, subset_indices)

        # Reset seeds so each run starts from the same initialization
        set_seed(cfg.seed)
        trainer = Trainer_DiversityP(cfg, chunk_dataset, compute_steps)
        last_metrics, best_metrics = trainer.train()

        results.append(
            {
                "dataset": cfg.dataset.name,
                "model": cfg.model.name,
                "method": cfg.method.name,
                "data_seed": cfg.data_seed,
                "model_seed": cfg.seed,
                "experiment": "patient_diversity_eval",
                "data_hours": actual_hours,
                "num_patients": cfg.dataset.compute_P,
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
    P_val = cfg.dataset.compute_P if hasattr(cfg.dataset, 'compute_P') else 'all'
    return (
        f"{ts}"
        f"__N_{cfg.dataset.compute_N}_S-{compute_steps}_B-{cfg.training.batch_size}"
        f"__ds-{cfg.data_seed}_ms-{cfg.seed}_P-{P_val}"
    )


def plot_from_csv(csv_path: str, num_classes: int, out_png: str):
    import pandas as pd
    df = pd.read_csv(csv_path)

    # Convert metrics to numeric (coerce invalid to NaN)
    for c in ["last_acc","best_acc","last_pr_auc","best_pr_auc","last_kappa","best_kappa","last_roc_auc","best_roc_auc","last_f1","best_f1"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("num_patients")
    x = df["num_patients"].to_numpy()

    # Choose metrics available
    metrics = []
    if num_classes == 2:
        if "last_acc" in df.columns and "best_acc" in df.columns:
            metrics.append(("acc","Accuracy"))
        if "last_pr_auc" in df.columns and "best_pr_auc" in df.columns:
            metrics.append(("pr_auc","PR AUC"))
        if "last_roc_auc" in df.columns and "best_roc_auc" in df.columns:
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
        ax.set_xlabel("P (num_patients)")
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


def resolve_compute_budget(cfg, total_samples: int):
    """
    Determine the fixed compute budget C for patient diversity evaluation.
    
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
    steps_per_epoch_full = int(math.ceil(total_samples / batch_size))
    compute_steps = int(spt_epochs * steps_per_epoch_full)
    compute_budget = compute_steps * batch_size
    
    print(
        f"Auto-calculated compute budget: for batch size of {batch_size}, {spt_epochs} epochs on {total_samples} samples "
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
