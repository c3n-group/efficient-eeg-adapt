import hydra
from omegaconf import DictConfig, OmegaConf
import sys
import os
import csv

# Add root directory to path to allow imports from models/ and rep_learn/
# This assumes main.py is in foundation_eeg/refactor/
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_path)

from trainer import Trainer
from utils.helper import set_seed, save_results

@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    set_seed(cfg.seed)
    
    trainer = Trainer(cfg)
    last_metrics, best_metrics = trainer.train()
    
    save_results(cfg, last_metrics, best_metrics)

if __name__ == "__main__":
    main()
