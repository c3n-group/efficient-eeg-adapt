import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from utils.helper import to_tensor
import os
import random
import lmdb
import pickle
from scipy import signal
from typing import Callable, Optional
class CustomDataset(Dataset):
    def __init__(
            self,
            data_dir,
            mode='train',
            transform: Optional[Callable] = None,
    ):
        super(CustomDataset, self).__init__()
        self.files = [os.path.join(data_dir, mode, file) for file in os.listdir(os.path.join(data_dir, mode))]
        self.transform = transform

    def __len__(self):
        return len((self.files))

    def __getitem__(self, idx):
        file = self.files[idx]
        data_dict = pickle.load(open(file, 'rb'))
        data = data_dict['X']
        label = data_dict['y']
        data = data.reshape(16, 10, 200)
        data = data / 100  # Normalize the data
        if self.transform:
            data = self.transform(data)
        return data, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label)


class LoadDataset(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.datasets_dir = cfg.dataset['datasets_dir']

    def get_data_loader(self):
        #build augmentation pipeline on for training
        #aug_fn = build_augmentation_pipeline(self.cfg, self.cfg.training.seed) if self.cfg.augmentation.enabled else None
        aug_fn = None
        train_set = CustomDataset(self.datasets_dir, mode='train', transform=aug_fn)
        val_set = CustomDataset(self.datasets_dir, mode='val', transform=None)
        test_set = CustomDataset(self.datasets_dir, mode='test', transform=None)
        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))
        data_loader = {
            'train': DataLoader(
                train_set,
                batch_size=self.cfg.training['batch_size'],
                collate_fn=train_set.collate,
                shuffle=True,
            ),
            'val': DataLoader(
                val_set,
                batch_size=self.cfg.training['batch_size'],
                collate_fn=val_set.collate,
                shuffle=False,
            ),
            'test': DataLoader(
                test_set,
                batch_size=self.cfg.training['batch_size'],
                collate_fn=test_set.collate,
                shuffle=False,
            ),
        }
        return data_loader

if __name__ == "__main__":
    
    print()