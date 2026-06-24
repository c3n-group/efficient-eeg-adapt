"""
Layer-unfreezing ablation for CHBMIT dataset.

Sweeps spt_unfreeze_layers over ["last1", "last2", "all"] on CHBMIT for
both cbramod and biot models to isolate the effect of SPT unfreezing depth.

    last1  – unfreeze only last layer during SPT
    last2  – unfreeze last two layers during SPT
    all    – unfreeze entire backbone during SPT

Run from src/ directory:
    python ablation_layer/main_layer.py -m ...
"""

import hydra
from omegaconf import DictConfig, OmegaConf
import sys
import os
import csv

# Insert src root at the front of sys.path so the local src/datasets/ package
# takes priority over the installed HuggingFace `datasets` library, which
# would otherwise shadow it and cause ModuleNotFoundError for datasets.chbmit.
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_path)

from ablation_layer.trainer_layer import LayerAblationTrainer
from utils.helper import set_seed


def save_results_layer(cfg, last_metrics, best_metrics):
    """Saves results to CSV, recording spt_unfreeze_layers in each row."""
    if not cfg.save_csv:
        return

    result_file = os.path.join(cfg.output_dir, "summary_results_layer.csv")
    os.makedirs(os.path.dirname(result_file), exist_ok=True)

    spt_epochs = cfg.dataset.method.spt_epochs if cfg.method.name == "step_up" else 0
    unfreeze_layers = cfg.method.get("spt_unfreeze_layers", "last1")

    row = {
        "model": cfg.model.name,
        "dataset": cfg.dataset.name,
        "method": cfg.method.name,
        "seed": cfg.seed,
        "spt_epochs": spt_epochs,
        "spt_unfreeze_layers": unfreeze_layers,
        # last-epoch metrics
        "last_acc": last_metrics.get("acc", ""),
        "last_roc_auc": last_metrics.get("roc_auc", ""),
        "last_pr_auc": last_metrics.get("pr_auc", ""),
        "last_kappa": last_metrics.get("kappa", ""),
        "last_f1": last_metrics.get("f1", ""),
        # best-model metrics
        "best_acc": best_metrics.get("acc", ""),
        "best_roc_auc": best_metrics.get("roc_auc", ""),
        "best_pr_auc": best_metrics.get("pr_auc", ""),
        "best_kappa": best_metrics.get("kappa", ""),
        "best_f1": best_metrics.get("f1", ""),
    }

    file_exists = os.path.isfile(result_file)
    with open(result_file, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"Layer ablation result saved to {result_file}")


@hydra.main(config_path="conf_layer", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    if cfg.method.name != "step_up":
        print(
            f"Skipping method '{cfg.method.name}' – "
            "layer ablation only applies to step_up."
        )
        return

    set_seed(cfg.seed)

    trainer = LayerAblationTrainer(cfg)
    last_metrics, best_metrics = trainer.train()

    save_results_layer(cfg, last_metrics, best_metrics)


if __name__ == "__main__":
    main()
