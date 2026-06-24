import importlib

def get_dataloader(cfg):
    # Dynamically import the dataset module specified in config
    module_name = cfg.dataset.module_name
    
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        module = importlib.import_module(f"datasets.{cfg.dataset.name}")

    
    if hasattr(module, 'LoadDataset'):
         loader_cls = getattr(module, 'LoadDataset')
         return loader_cls(cfg).get_data_loader()
    else:
        raise ImportError(f"Could not find LoadDataset in {module_name}")
