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
            files,
            transform: Optional[Callable] = None,
    ):
        super(CustomDataset, self).__init__()
        self.data_dir = data_dir
        self.files = files
        self.transform = transform

    def __len__(self):
        return len((self.files))

    def __getitem__(self, idx):
        file = self.files[idx]
        data_dict = pickle.load(open(os.path.join(self.data_dir, file), "rb"))
        data = data_dict['signal']
        label = int(data_dict['label'][0]-1)
        # data = signal.resample(data, 1000, axis=-1)
        data = data.reshape(16, 5, 200)
        data = data / 100
        if self.transform:
            data = self.transform(data)
        return data, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label).long()


class LoadDataset(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.datasets_dir = cfg.dataset['datasets_dir']

    def get_data_loader(self):
        train_files = os.listdir(os.path.join(self.datasets_dir, "processed_train"))
        val_files = os.listdir(os.path.join(self.datasets_dir, "processed_eval"))
        test_files = os.listdir(os.path.join(self.datasets_dir, "processed_test"))

        #build augmentation pipeline on for training
        #aug_fn = build_augmentation_pipeline(self.cfg, self.cfg.training.seed) if self.cfg.augmentation.enabled else None
        aug_fn = None
        train_set = CustomDataset(os.path.join(self.datasets_dir, "processed_train"), train_files, transform=aug_fn)
        val_set = CustomDataset(os.path.join(self.datasets_dir, "processed_eval"), val_files, transform=None)
        test_set = CustomDataset(os.path.join(self.datasets_dir, "processed_test"), test_files, transform=None)

        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set)+len(val_set)+len(test_set))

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


