import os
import torch
import torch.nn as nn
from scipy import signal
from models.biot import BIOTEncoder
from models.cbramod import CBraMod
from einops.layers.torch import Rearrange

def get_model(cfg, device):
    model_name = cfg.model.name
    num_classes = cfg.dataset.num_classes
    
    backbone = None
    classifier = None
    
    if model_name == 'cbramod':
        backbone = CBraMod(
            in_dim=cfg.model.in_dim, 
            out_dim=cfg.model.out_dim, 
            d_model=cfg.model.d_model,
            dim_feedforward=cfg.model.dim_feedforward, 
            seq_len=cfg.model.seq_len, 
            n_layer=cfg.model.n_layer, 
            nhead=cfg.model.nhead
        )
        if cfg.model.use_pretrained_weights:
             ckpt = torch.load(os.path.join(cfg.weights_dir_base, cfg.model.weights_path), map_location=device)
             backbone.load_state_dict(ckpt)
        #backbone.proj_out = nn.Identity()
        
        # Classifier
        # For binary classification (num_classes=2), we want 1 output neuron
        out_features = 1 if num_classes == 2 else num_classes
        seconds_in_window = 10 if cfg.dataset.name in ['chbmit', 'tuab'] else 5
        cfg.dataset.name 
        if cfg.training.full_ft and cfg.dataset.name in ['chbmit', 'tuab']:
            classifier = nn.Sequential(
                Rearrange('b c s d -> b (c s d)'),
                nn.Linear(16 * seconds_in_window * 200, seconds_in_window * 200),
                nn.ELU(),
                nn.Dropout(cfg.full_finetuning.dropout),
                nn.Linear(seconds_in_window * 200, 200),
                nn.ELU(),
                nn.Dropout(cfg.full_finetuning.dropout),
                nn.Linear(200, out_features),
                Rearrange('b 1 -> (b 1)'),
            )
        elif cfg.training.full_ft and cfg.dataset.name == 'tuev':
            classifier = nn.Sequential(
                Rearrange('b c s d -> b (c s d)'),
                nn.Linear(16 * seconds_in_window * 200, seconds_in_window * 200),
                nn.ELU(),
                nn.Dropout(cfg.full_finetuning.dropout),
                nn.Linear(seconds_in_window * 200, 200),
                nn.ELU(),
                nn.Dropout(cfg.full_finetuning.dropout),
                nn.Linear(200, out_features),
            )
        else:
            classifier = nn.Sequential(
                Rearrange('b c s d -> b (c s d)'),
                nn.LazyLinear(out_features)
            )
        print(f'CbraMod classifier structure: {classifier}')
        
    elif model_name == 'biot':
        backbone = BIOTEncoder(
            emb_size=cfg.model.emb_size, 
            heads=cfg.model.heads, 
            depth=cfg.model.depth, 
            n_channels=cfg.model.n_channels
        )
        if cfg.model.use_pretrained_weights:
             ckpt = torch.load(os.path.join(cfg.weights_dir_base, cfg.model.weights_path), map_location=device)
             backbone.load_state_dict(ckpt)
        
        out_features = 1 if num_classes == 2 else num_classes
        seconds_in_window = 10 if cfg.dataset.name in ['chbmit', 'tuab'] else 5
        cfg.dataset.name 
        if cfg.training.full_ft:
            classifier = nn.Sequential(
            nn.ELU(),
            nn.Linear(cfg.model.emb_size, out_features),
        )
        else:
            classifier = nn.Linear(cfg.model.emb_size, out_features)
        print(f'Biot classifier structure: {classifier}')
                                               
    model = UnifiedModel(backbone, classifier, model_name, num_classes)
    return model.to(device)


class UnifiedModel(nn.Module):
    def __init__(self, backbone, classifier, model_name, num_classes):
        super().__init__()
        self.backbone = backbone
        self.classifier = classifier
        self.model_name = model_name
        self.is_multilabel = (num_classes == 2) # e.g. TUEV=6(multiclass), TUAB=2(binary/multilabel?)
        # Original code uses BCE for CHB-MIT/TUAB (2 classes) and CE for TUEV (6 classes)
        
    def forward(self, x):
        # x shape: (B, C, P, K)
        
        if self.model_name == 'cbramod':
            # CBRAMod expects x directly (B, C, P, K)
            feats = self.backbone(x) # (B, C, S, D)
            return self.classifier(feats).squeeze(-1) # (B, num_classes) or (B) if binary
            
        elif self.model_name == 'biot':
            bz, ch_num, seq_len, patch_size = x.shape
            x_flat = x.view(bz, ch_num, seq_len * patch_size)
            feats = self.backbone(x_flat) # (B, Emb)
            return self.classifier(feats).squeeze(-1)

    def extract_features(self, x):
        """Extract features before the final classification head."""
        if self.model_name == 'cbramod':
            feats = self.backbone(x) # (B, C, S, D)
            # Flatten like the classifier does
            B = feats.shape[0]
            return feats.reshape(B, -1)
            
        elif self.model_name == 'biot':
            bz, ch_num, seq_len, patch_size = x.shape
            x_flat = x.view(bz, ch_num, seq_len * patch_size)
            feats = self.backbone(x_flat) # (B, Emb)
            return feats
            
