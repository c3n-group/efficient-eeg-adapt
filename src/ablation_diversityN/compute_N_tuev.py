import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hydra
from omegaconf import DictConfig, OmegaConf
from dataset_pretrain.pretraining_data_loader import PretrainingDataset
from utils.helper import make_N_ladder_from_fractions

@hydra.main(config_path="conf_diversity", config_name="config", version_base=None)
def compute_sweep_values(cfg: DictConfig):
    """Compute N ladder values based on config and print sweep command"""
    
    # Load dataset using config
    pretrain_dataset = PretrainingDataset(cfg.dataset.pretrain_datasets_dir)
    total_samples = len(pretrain_dataset)
    
    # Get batch size from config
    batch_size = cfg.training.batch_size
    
    # Resolve compute budget from config
    compute_budget = total_samples * cfg.dataset.method.spt_epochs  # Assuming spt_epochs is the effective epochs for compute budget calculation
    
    # Get N values
    N_values = make_N_ladder_from_fractions(
        N_full=total_samples,
        C=compute_budget,
        r_max=20.0,
        fractions=(1.0, 0.75, 0.5, 0.4, 0.3, 0.25, 0.2),
        round_to=batch_size
    )
    
    print(f"\n=== Dataset: {cfg.dataset.name} ===")
    print(f"Pretrain path: {cfg.dataset.pretrain_datasets_dir}")
    print(f"Total samples: {total_samples}")
    print(f"Batch size: {batch_size}")
    print(f"Compute budget: {compute_budget}")
    print(f'steps=N*E/B:{total_samples*cfg.dataset.method.spt_epochs/batch_size}')
    print(f"\nN values for sweep:")
    print(",".join(map(str, N_values)))
    

if __name__ == "__main__":
    compute_sweep_values()