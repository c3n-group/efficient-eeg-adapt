import pickle
import torch
import lmdb
from torch.utils.data import Dataset
from typing import Callable, Optional
import numpy as np

def to_tensor(array):
    return torch.from_numpy(array).float()

class PretrainingDataset(Dataset):
    def __init__(
            self,
            dataset_dir,
            transform: Optional[Callable] = None
    ):
        super(PretrainingDataset, self).__init__()
        self.dataset_dir = dataset_dir
        self.transform = transform
        self.db = None
        
        # Read keys from DB then close
        env = lmdb.open(dataset_dir, readonly=True, lock=False, readahead=True, meminit=False)
        with env.begin(write=False) as txn:
            self.keys = pickle.loads(txn.get('__keys__'.encode()))
        env.close()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        if self.db is None:
            self.db = lmdb.open(self.dataset_dir, readonly=True, lock=False, readahead=True, meminit=False)
            
        key = self.keys[idx]

        with self.db.begin(write=False) as txn:
            patch = pickle.loads(txn.get(key.encode()))

        # Apply augmentations if transform is provided
        # The transform function expects numpy array and returns numpy array
        if self.transform:
            patch = self.transform(patch)
        
        patch = to_tensor(patch)
        return patch

if __name__ == '__main__':
    print("Pretraining dataset loader test")
    dataset_tuh = PretrainingDataset('$WORK/datasets/tuh_eeg/test_logger.lmdb')
    print("data loaded")
    print(len(dataset_tuh))
    print(dataset_tuh[0].shape)
    
    


