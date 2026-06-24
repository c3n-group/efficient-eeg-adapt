import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss
from torch.nn.parameter import UninitializedParameter
from tqdm import tqdm
import os
import csv
import numpy as np
from timeit import default_timer as timer
from sklearn.metrics import balanced_accuracy_score, f1_score, cohen_kappa_score, roc_auc_score, precision_recall_curve, auc
import wandb

from model_factory import get_model
from refactor_datasets import get_dataloader
from torch.utils.data import DataLoader
from dataset_pretrain.pretraining_data_loader import PretrainingDataset
from visualization import generate_visualizations
# from models.moirai import MoiraiStepUpModel
from models.biot import BIOTEncoder, UnsupervisedPretrain, ClassificationHead
from models.cbramod import CBraMod
# from models.moment import MomentSPTModel
from utils.helper import generate_mask
from utils.loss import TimeReconstructionLoss
import copy

class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(f"cuda:{cfg.training.cuda}" if torch.cuda.is_available() else "cpu")
        self.use_wandb = self.cfg.training.wandb
        self.wandb = None
        
        # Load Data
        self.dataloaders = get_dataloader(cfg)
        self.train_loader = self.dataloaders['train']
        self.val_loader = self.dataloaders['val']
        self.test_loader = self.dataloaders['test']
        
        # Load Model
        self.model = get_model(cfg, self.device)
        
        # Methods Setup (Freeze/Unfreeze) - Defaults to LP setup for safety
        self.setup_freezing(phase='lp' if cfg.method.name != 'step_up' else 'spt') 
        
        # Optimizer & Loss
        self.setup_optimization()

        if self.use_wandb:
            self._init_wandb()

    def _init_wandb(self):
        project_name = os.environ.get("WANDB_PROJECT", "EEG_MICCAI26")
        run_name = self.cfg.get("job_name", None)
        total_spt_epochs = self.cfg.dataset.method.get("spt_epochs", None)
        mode = "full_ft" if self.cfg.training.get("full_ft", False) else "lp"

        tags = [
            f"mode:{mode}",
            f"dataset:{self.cfg.dataset.name}",
            f"method:{self.cfg.method.name}",
            f"seed:{self.cfg.seed}",
            f"model:{self.cfg.model.name}",
        ]
        if total_spt_epochs is not None:
            tags.append(f"spt_epochs:{total_spt_epochs}")

        config = {
            "mode": mode,
            "dataset": self.cfg.dataset.name,
            "method": self.cfg.method.name,
            "seed": self.cfg.seed,
            "model": self.cfg.model.name,
            "total_spt_epochs": total_spt_epochs,
        }

        self.wandb = wandb
        self.wandb.init(
            project=project_name,
            name=run_name,
            tags=tags,
            config=config,
            dir=self.cfg.output_dir,
        )
        
    def setup_freezing(self, phase='lp'):
        """
        phase: 'lp' (Linear Probe) or 'spt' (Step-Up Pretraining)
        """
        method = self.cfg.method.name
        model_name = self.cfg.model.name
        print(f"Applying method: {method}, Phase: {phase}, Model: {model_name}")
        
        trainable_params = []
        frozen_params = []
        
        # 1. Reset everything to frozen first (backbone)
        if phase == 'lp':
            # For LP: Backbone is completely frozen
            for param in self.model.backbone.parameters():
                param.requires_grad = False
            # Classifier is trainable
            for param in self.model.classifier.parameters():
                param.requires_grad = True
                
        elif phase == 'spt':
            # SPT phase: Unfreeze specific layers based on model type
            # This is handled in _train_step_up_pretraining for the SPT model
            pass

        
        # Stats
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                trainable_params.append(name)
                print(f"Trainable: {name}")
            else:
                frozen_params.append(name)
                print(f"Frozen: {name}")

        # Count actual number of parameters (not just tensors)
        frozen_count = sum(p.numel() for p in self.model.parameters() if not p.requires_grad and not isinstance(p, torch.nn.parameter.UninitializedParameter))
        trainable_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad and not isinstance(p, torch.nn.parameter.UninitializedParameter))
        
        print(f"\n{'='*30} printing stats for {phase} phase {'='*30}")
        print(f"  Frozen parameters: {frozen_count:,}")
        print(f"  Trainable parameters: {trainable_count:,}")
        print(f"{'='*60}\n")

    def setup_optimization(self):
        if self.cfg.dataset.num_classes == 2:
            self.criterion = BCEWithLogitsLoss()
        else:
            self.criterion = CrossEntropyLoss(label_smoothing=self.cfg.training.label_smoothing)
             
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.cfg.training.finetune_lr,
            betas = (self.cfg.training.finetune_beta1, self.cfg.training.finetune_beta2),
            weight_decay=self.cfg.training.finetune_weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=self.cfg.dataset.training.epochs * len(self.train_loader),
            #eta_min=1e-6 #for biot and cbramod
            eta_min=1e-5 #for moment model
        )

    def train_step_up_pretraining(self):
        print("Starting Step-Up Pretraining (SPT)...")
        model_name = self.cfg.model.name
        spt_anchor_lambda = self.cfg.method.spt_anchor_l2sp_lambda

        if model_name not in ['biot', 'cbramod']:
            print(f"Step-up pretraining not implemented for {model_name}, skipping SPT phase.")
            return
        
        # 1. Dataloader
        pretrained_dataset = PretrainingDataset(
            dataset_dir=self.cfg.dataset['pretrain_datasets_dir'],
            transform=None
        )
        print("Pretraining dataset size:", len(pretrained_dataset))

        pretrain_loader = DataLoader(
            pretrained_dataset,
            batch_size=self.cfg.training['batch_size'],
            num_workers=0,
            shuffle=True,
        )
        
        # 2. Model-specific setup
        # if model_name == 'moirai':
        #     spt_model = self.setup_moirai_spt()
        #     criterion = None  # Moirai uses internal masked NLL
        if model_name == 'biot':
            spt_model = self.setup_biot_spt()
            criterion = nn.CosineEmbeddingLoss().to(self.device)
        elif model_name == 'cbramod':
            spt_model = self.setup_cbramod_spt()
            criterion = TimeReconstructionLoss(reduction='mean').to(self.device)
        # elif model_name == 'moment':
        #     spt_model = self.setup_moment_spt()
        #     criterion = None  # MOMENT computes loss internally from reconstruction output
        spt_model = spt_model.to(self.device)

        # 3. L2-SP Anchor Setup (if enabled)
        if spt_anchor_lambda is not None and spt_anchor_lambda > 0:
            print(f"Using L2-SP regularization with lambda={spt_anchor_lambda}")
            spt_anchor_params = {
                name: p.detach().clone()
                for name, p in spt_model.named_parameters()
                if p.requires_grad
            }
        
        else:
            print("L2-SP regularization disabled.")   
        
        # 4. Optimizer
        lr = self.cfg.method.spt_lr
        wd = self.cfg.method.spt_weight_decay
        b1 = self.cfg.method.spt_beta1
        b2 = self.cfg.method.spt_beta2
        optimizer = torch.optim.AdamW(
            [p for p in spt_model.parameters() if p.requires_grad],
            lr=lr, weight_decay=wd, betas=(b1, b2)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.cfg.dataset.method.spt_epochs * len(pretrain_loader), eta_min=1e-6
        )
        
        # 5. Training Loop
        epochs = self.cfg.dataset.method.spt_epochs
        best_loss = float('inf')
        best_spt_path = None
        
        for epoch in range(epochs):
            spt_model.train()
            epoch_losses = []
            
            for batch_idx, x in enumerate(tqdm(pretrain_loader, mininterval=10, desc=f"SPT Epoch {epoch+1}/{epochs}")):
                optimizer.zero_grad()
                x = x.to(self.device, dtype=torch.float32)

                # Normalize input
                if self.cfg.dataset.name == 'chbmit':
                    x = x / 700.0
                else:
                    x = x / 100.0
                
                # Model-specific forward pass
                # if model_name == 'moirai':
                #     loss = self.moirai_spt_forward(x, spt_model)
                if model_name == 'biot':
                    loss = self.biot_spt_forward(x, spt_model, criterion)
                elif model_name == 'cbramod':
                    loss = self.cbramod_spt_forward(x, spt_model, criterion)
                # elif model_name == 'moment':
                #     loss = self.moment_spt_forward(x, spt_model)
                
                # L2-SP Regularization on trainable params (if enabled)
                if spt_anchor_lambda is not None and spt_anchor_lambda > 0:
                    l2sp_loss = 0.0
                    for name, param in spt_model.named_parameters():
                        if param.requires_grad and name in spt_anchor_params:
                            anchor_param = spt_anchor_params[name]
                            l2sp_loss += torch.sum((param - anchor_param) ** 2)
                    loss += spt_anchor_lambda * l2sp_loss
                #added during l2-sp fail on cbramod one of the lambda and biot all
                #as a precaution to rule out nan loss as a cause
                if not torch.isfinite(loss):
                    print(f"WARNING: non-finite SPT loss ({loss.item():.4g}) at batch {batch_idx} epoch {epoch+1}; skipping batch.")
                    optimizer.zero_grad()
                    continue

                loss.backward()
                
                clip_value = self.cfg.training.get('clip_value', 1.0)
                if clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(spt_model.parameters(), clip_value)
                
                optimizer.step()
                scheduler.step()
                
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            lr_current = optimizer.param_groups[0]['lr']
            print(f"SPT Epoch {epoch+1}/{epochs}: Avg Loss={avg_loss:.6f}, LR={lr_current:.8f}")

            if self.use_wandb:
                self.wandb.log(
                    {
                        "spt/avg_loss": float(avg_loss),
                        "spt/lr": float(lr_current),
                        "spt/epoch": epoch + 1,
                    }
                )
            
            # Save checkpoint if best
            if avg_loss < best_loss:
                best_loss = avg_loss
                spt_save_dir = os.path.join(self.cfg.output_dir, "spt_checkpoints")
                os.makedirs(spt_save_dir, exist_ok=True)
                spt_prefix = self.cfg.get(
                    "job_name",
                    f"{self.cfg.dataset.name}_{self.cfg.model.name}_{self.cfg.method.name}_seed{self.cfg.seed}",
                )
                best_spt_path = os.path.join(spt_save_dir, f"spt_{spt_prefix}_best.pth")
                torch.save(spt_model.state_dict(), best_spt_path)
                print(f"✓ Saved best SPT model to {best_spt_path}")

        # Load best SPT weights before transferring
        if best_spt_path and os.path.exists(best_spt_path):
            print(f"Loading best SPT model from {best_spt_path}")
            spt_model.load_state_dict(torch.load(best_spt_path, map_location=self.device))
        
        # 6. Transfer weights to main backbone
        print("Transferring SPT weights to backbone...")
        # if model_name == 'moirai':
        #     self.model.backbone.moirai.load_state_dict(spt_model.moirai.state_dict())
        if model_name == 'biot':
            # For BIOT, spt_model.biot contains the encoder
            self.model.backbone.load_state_dict(spt_model.biot.state_dict())
        elif model_name == 'cbramod':
            # For CBraMod, transfer the entire spt_model weights
            self.model.backbone.load_state_dict(spt_model.state_dict())
        # elif model_name == 'moment':
        #     # Transfer encoder (potentially updated last block) and patch_embedding
        #     # spt_model.model  -> MOMENTPipeline in reconstruction mode
        #     # self.model.backbone.model -> MOMENTPipeline in embed mode
        #     self.model.backbone.model.encoder.load_state_dict(
        #         spt_model.model.encoder.state_dict()
        #     )
        #     self.model.backbone.model.patch_embedding.load_state_dict(
        #         spt_model.model.patch_embedding.state_dict()
        #     )
        print("✓ Transfer complete. Backbone updated with SPT weights.")
        
        # Clean up
        del spt_model
        del optimizer
        torch.cuda.empty_cache()
    
    # === COMMENTED OUT: MOIRAI removed ===
    '''
    def setup_moirai_spt(self):
        """Setup Moirai model for SPT with last encoder layer unfrozen"""
        hf_model_name = self.cfg.model.hf_model_name
        patch_len = self.cfg.model.moirai_patch_len

        spt_model = MoiraiStepUpModel(hf_model_name, patch_len=patch_len)

        # Freeze all params first
        for param in spt_model.parameters():
            param.requires_grad = False

        # Unfreeze only the last encoder layer (layer 5 for small Moirai)
        for name, param in spt_model.named_parameters():
            if "moirai.encoder.layers.5" in name:
                param.requires_grad = True
                print(f"✓ Unfrozen for SPT: {name}")

        return spt_model
    '''

    def setup_biot_spt(self):
        """Setup BIOT model for SPT with last 2 transformer layers unfrozen"""
        emb_size = self.cfg.model.emb_size
        heads = self.cfg.model.heads
        depth = self.cfg.model.depth
        n_channels = self.cfg.model.n_channels
        
        spt_model = UnsupervisedPretrain(
            emb_size=emb_size,
            heads=heads,
            depth=depth,
            n_channels=n_channels
        )
        
        # Load pretrained foundation model weights if available
        foundation_dir = self.cfg.model.get('foundation_dir', '')
        if foundation_dir and os.path.exists(foundation_dir):
            print(f"Loading BIOT foundation weights from {foundation_dir}")
            checkpoint = torch.load(foundation_dir, map_location=self.device)
            spt_model.biot.load_state_dict(checkpoint)
            print("✓ Loaded BIOT foundation weights")
        
        # Freeze all params first
        for param in spt_model.parameters():
            param.requires_grad = False
        
        # Unfreeze last 2 transformer layers (layers 2 and 3 for depth=4) + prediction head
        for name, param in spt_model.named_parameters():
            if ('biot.transformer.layers.layers.3' in name or 
                #'biot.transformer.layers.layers.2' in name or 
                'prediction' in name):
                param.requires_grad = True
                print(f"✓ Unfrozen for SPT: {name}")
        
        return spt_model
    
    
    def setup_cbramod_spt(self):
        """Setup CBraMod model for SPT with last 2 transformer layers unfrozen"""
        in_dim = self.cfg.model.in_dim
        out_dim = self.cfg.model.out_dim
        d_model = self.cfg.model.d_model
        dim_feedforward = self.cfg.model.dim_feedforward
        seq_len = self.cfg.model.seq_len
        n_layer = self.cfg.model.n_layer
        nhead = self.cfg.model.nhead
        
        spt_model = CBraMod(
            in_dim=in_dim,
            out_dim=out_dim,
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            seq_len=seq_len,
            n_layer=n_layer,
            nhead=nhead
        )
        
        # Load pretrained foundation model weights if available
        foundation_dir = self.cfg.model.get('foundation_dir', '')
        if foundation_dir and os.path.exists(foundation_dir):
            print(f"Loading CBraMod foundation weights from {foundation_dir}")
            checkpoint = torch.load(foundation_dir, map_location=self.device)
            spt_model.load_state_dict(checkpoint)
            print("✓ Loaded CBraMod foundation weights")
        
        # Freeze all params first
        for param in spt_model.parameters():
            param.requires_grad = False
        
        # Unfreeze last 2 transformer layers (layers 10 and 11 for n_layer=12) + proj_out
        for name, param in spt_model.named_parameters():
            if ('encoder.layers.11' in name or 
                #'encoder.layers.10' in name or 
                'proj_out' in name):
                param.requires_grad = True
                print(f"✓ Unfrozen for SPT: {name}")
        
        return spt_model
    
    # === COMMENTED OUT: MOMENT/MOIRAI removed ===
    '''
    def setup_moment_spt(self):
        """
        Setup MOMENT for SPT.

        Freezes the whole model then unfreezes only the last transformer block
        of the T5 encoder + final_layer_norm + the PretrainHead (head).
        This mirrors the SPT recipe used for BIOT (last 1 of 4 blocks) and
        CBraMod (last 1 of 12 blocks).

        MOMENT-1-small  (flan-t5-small):  8 blocks  -> unfreeze block.7
        MOMENT-1-large  (flan-t5-large): 24 blocks  -> unfreeze block.23
        """
        hf_model_name = self.cfg.model.hf_model_name

        spt_model = MomentSPTModel(hf_model_name)

        # Freeze everything first
        for param in spt_model.parameters():
            param.requires_grad = False

        # Determine last encoder block index from model name
        if "large" in hf_model_name.lower():
            last_block = 23
        else:
            last_block = 7  # small (default MOMENT-1-small)
        # Unfreeze last 2 encoder blocks + final norm + PretrainHead
        for name, param in spt_model.named_parameters():
            if (
                f"model.encoder.block.{last_block}" in name
                or f"model.encoder.block.{last_block - 1}" in name
                or "model.encoder.final_layer_norm" in name
                or "model.head" in name
            ):
                param.requires_grad = True
                print(f"Unfrozen for SPT: {name}")

        return spt_model

    def moment_spt_forward(self, x, spt_model):
        """
        Forward pass for MOMENT SPT using masked patch reconstruction.

        Pre-training objective (Goswami et al. 2024, sec 3.1):
          MOMENT randomly masks patches, encodes the partially observed
          sequence with T5, and reconstructs the masked patches via a
          linear PretrainHead.  Loss = MSE on masked positions only.

        Mask convention in MOMENT: pretrain_mask=0 -> masked, 1 -> observed.
        We expand (B, T) -> (B, C, T) to match reconstruction shape.
        """
        bz, ch_num, patch_num, patch_size = x.shape
        x_flat = x.view(bz, ch_num, patch_num * patch_size)

        mask_ratio = self.cfg.method.get("mask_ratio", 0.5)
        output = spt_model(x_flat, mask_ratio=mask_ratio)

        reconstruction = output.reconstruction
        pretrain_mask = output.pretrain_mask

        mask_3d = (1.0 - pretrain_mask.float()).unsqueeze(1).expand_as(reconstruction)

        n_masked = mask_3d.sum()
        if n_masked > 0:
            loss = ((reconstruction - x_flat) ** 2 * mask_3d).sum() / n_masked
        else:
            loss = ((reconstruction - x_flat) ** 2).mean()

        return loss

    def moirai_spt_forward(self, x, spt_model):
        """Forward pass for Moirai SPT using masked NLL loss"""
        bz, ch_num, patch_num, patch_size = x.shape
        mask_ratio = self.cfg.method.get("mask_ratio", 0.5)
        mask = generate_mask(
            bz, ch_num, patch_num,
            mask_ratio=mask_ratio,
            device=self.device
        ).bool()

        loss = spt_model(x, mask)
        return loss
    '''

    def biot_spt_forward(self, x, spt_model, criterion):
        """Forward pass for BIOT SPT using contrastive loss"""
        bz, ch_num, patch_num, patch_size = x.shape
        # BIOT expects (batch, channels, time_samples)
        x = x.view(bz, ch_num, patch_num * patch_size)
        
        # BIOT's UnsupervisedPretrain returns (perturbed_emb, target_emb)
        emb_perturbed, emb_target = spt_model(x)
        
        # Contrastive loss: perturbed and target should be similar (target=1)
        target = torch.ones(bz).to(self.device)
        loss = criterion(emb_perturbed, emb_target, target)
        
        return loss
    
    def cbramod_spt_forward(self, x, spt_model, criterion):
        """Forward pass for CBraMod SPT using masked time reconstruction loss"""
        bz, ch_num, patch_num, patch_size = x.shape
        
        # Generate mask for reconstruction
        mask_ratio = self.cfg.method.get('mask_ratio', 0.5)
        mask = generate_mask(
            bz, ch_num, patch_num,
            mask_ratio=mask_ratio,
            device=self.device
        )
        
        # Forward pass with mask
        y = spt_model(x, mask=mask)
        
        # Compute reconstruction loss on masked patches
        loss = criterion(y, x, mask=mask)
        
        return loss

    def train(self):
        # Step-Up Phase 1: Pretraining
        if self.cfg.method.name == 'step_up' and not self.cfg.training.get('ft_only', False):
            #step up training 
            #print self.model weights before step up
            initial_sum = sum(p.sum().item() for p in self.model.parameters() if not isinstance(p, torch.nn.parameter.UninitializedParameter))
            print(f"Initial {self.cfg.method.name} weight sum: {initial_sum}")

            self.train_step_up_pretraining()

            #print model weights after step up
            post_spt_sum = sum(p.sum().item() for p in self.model.parameters() if not isinstance(p, torch.nn.parameter.UninitializedParameter))
            print(f"Post-SPT weight sum: {post_spt_sum}")
             
            # Step-Up Phase 2: Linear Probe Setup
            # steup is done now and we move forward with fientuning with linear probe (now containing SPT weights)
            self.setup_freezing(phase='lp')
            # Re-initialize optimizer for the LP phase (only classifier trainable)
            self.setup_optimization()
        
        #Linear Probe Fine-tuning
        best_val_main_metric = 0.0
        best_epoch = 0
        best_model_test_metrics = {}
        last_model_test_metrics = {}
        
        test_interval = self.cfg.training.get("test_interval", 5)
        
        # Determine main metric for model selection
        if self.cfg.dataset.num_classes == 2:
            main_metric_name = 'roc_auc'  # For binary, prioritize ROC AUC
        else:
            main_metric_name = 'kappa'  # For multiclass, prioritize F1 score
        #main_metric_name = 'acc' # balanced_accuracy

        # Setup model save directory
        model_save_dir = os.path.join(self.cfg.output_dir, "model_weights")
        os.makedirs(model_save_dir, exist_ok=True)
        # Prefer cfg.job_name so sweep dimensions (e.g. spt_unfreeze_layers in layer ablation,
        # compute_N in diversityN, etc.) end up in the filename. Falls back to the old
        # pattern for configs that don't define job_name.
        base_filename = self.cfg.get(
            "job_name",
            f"{self.cfg.dataset.name}_{self.cfg.model.name}_{self.cfg.method.name}_seed{self.cfg.seed}",
        )
        best_model_path = os.path.join(model_save_dir, f"{base_filename}_best.pth")
        final_model_path = os.path.join(model_save_dir, f"{base_filename}_final.pth")
        
        for epoch in range(self.cfg.dataset.training.epochs):
            self.model.train()
            train_loss = 0
            
            for x, y in tqdm(self.train_loader, desc=f"Epoch {epoch+1}"):
                self.optimizer.zero_grad()
                x = x.to(self.device, dtype=torch.float32)
                y = y.to(self.device)
                
                out = self.model(x)
                
                if self.cfg.dataset.num_classes == 2:
                     # For binary case, y might need to be (B, 1) or (B)
                     # Check shape
                     if out.shape != y.shape:
                         if out.dim() == 1:
                             out = out.unsqueeze(1)
                         if y.dim() == 1:
                             y = y.unsqueeze(1)
                     
                     loss = self.criterion(out, y.float())
                else:
                     loss = self.criterion(out, y.long())
                     
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                train_loss += loss.item()
            
            # Validation
            val_metrics = self.evaluate(self.val_loader)
            current_val_main = val_metrics[main_metric_name]
            
            print(f"Epoch {epoch+1} Loss: {train_loss/len(self.train_loader):.4f} Val {main_metric_name}: {current_val_main:.4f}")

            if self.use_wandb:
                log_payload = {
                    "ft/train_loss": float(train_loss / len(self.train_loader)),
                    "ft/epoch": epoch + 1,
                    "ft/lr": float(self.optimizer.param_groups[0]['lr']),
                }
                for key, value in val_metrics.items():
                    if value is None:
                        continue
                    log_payload[f"val/{key}"] = float(value)
                self.wandb.log(log_payload)
            
            if current_val_main > best_val_main_metric:
                best_val_main_metric = current_val_main
                # # Compute test metrics for the best model so far
                best_model_test_metrics = self.evaluate(self.test_loader)
                print(f"New Best Val! Test Metrics: {best_model_test_metrics}")
                best_epoch = epoch + 1 
                torch.save(self.model.state_dict(), best_model_path)
                print(f"New Best Val! Saved model to: {best_model_path}")
                #log best model test metrics to wandb
                if self.use_wandb:
                    test_log_payload = {
                        "best_model_test/epoch": best_epoch,
                    }
                    for key, value in best_model_test_metrics.items():
                        if value is None:
                            continue
                        test_log_payload[f"best_model_test/{key}"] = float(value)
                    self.wandb.log(test_log_payload)

            # Periodic Testing
            if (epoch + 1) % test_interval == 0:
                periodic_test_metrics = self.evaluate(self.test_loader)
                print(f"Periodic Test (Epoch {epoch+1}): {periodic_test_metrics}")
        
        # Final Test (Last Epoch) — also capture raw predictions for bootstrap
        last_model_test_metrics, y_true, last_y_score, last_y_pred = self.evaluate(
            self.test_loader, return_predictions=True
        )
        print(f"Final Test Metrics (Last Epoch): {last_model_test_metrics}")

        #save the final model
        torch.save(self.model.state_dict(), final_model_path)
        print(f"Final model saved to: {final_model_path}")

        # Visualization
        print("Starting visualization on Test Set...")
        #load best model weights for visualization
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        self.visualize_features(self.test_loader, "test_end")

        # Save test-set predictions for downstream bootstrap analysis
        _, _, best_y_score, best_y_pred = self.evaluate(self.test_loader, return_predictions=True)
        pred_dir = os.path.join(self.cfg.output_dir, "predictions")
        os.makedirs(pred_dir, exist_ok=True)
        prefix = self.cfg.get("job_name", base_filename)
        np.save(os.path.join(pred_dir, f"{prefix}_y_true.npy"), y_true)
        np.save(os.path.join(pred_dir, f"{prefix}_best_y_score.npy"), best_y_score)
        np.save(os.path.join(pred_dir, f"{prefix}_best_y_pred.npy"), best_y_pred)
        np.save(os.path.join(pred_dir, f"{prefix}_last_y_score.npy"), last_y_score)
        np.save(os.path.join(pred_dir, f"{prefix}_last_y_pred.npy"), last_y_pred)
        print(f"Saved test predictions (best+last) to {pred_dir}/{prefix}_*.npy")

        if self.use_wandb:
            self.wandb.finish()
        
        return last_model_test_metrics, best_model_test_metrics

    def evaluate(self, loader, return_predictions=False):
        self.model.eval()

        truths = []
        preds = []
        scores = []   # for binary: list of floats; for multiclass: list of (B, C) arrays

        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device, dtype=torch.float32)
                y = y.to(self.device)
                out = self.model(x)

                if self.cfg.dataset.num_classes == 2:
                    if out.dim() == 1:
                         out = out.unsqueeze(1)
                    if y.dim() == 1:
                         y = y.unsqueeze(1)

                    score = torch.sigmoid(out)
                    predicted = (score > 0.5).long()

                    scores.extend(score.cpu().squeeze().numpy().tolist())
                    preds.extend(predicted.cpu().squeeze().numpy().tolist())
                    truths.extend(y.long().cpu().squeeze().numpy().tolist())

                else:
                    score = torch.softmax(out, dim=1)
                    _, predicted = torch.max(out, 1)

                    # Collect full (B, C) softmax so bootstrap can recompute any metric
                    scores.append(score.cpu().numpy())
                    preds.extend(predicted.cpu().squeeze().numpy().tolist())
                    truths.extend(y.long().cpu().squeeze().numpy().tolist())

        truths = np.array(truths)
        preds = np.array(preds)
        if self.cfg.dataset.num_classes == 2:
            scores = np.array(scores)              # (N,)
        else:
            scores = np.concatenate(scores, axis=0)  # (N, C)

        metrics = {}
        metrics['acc'] = balanced_accuracy_score(truths, preds)

        if self.cfg.dataset.num_classes == 2:
            metrics['roc_auc'] = roc_auc_score(truths, scores)
            precision, recall, _ = precision_recall_curve(truths, scores, pos_label=1)
            metrics['pr_auc'] = auc(recall, precision)
        else:
            metrics['f1'] = f1_score(truths, preds, average='weighted')
            metrics['kappa'] = cohen_kappa_score(truths, preds)

        if return_predictions:
            return metrics, truths, scores, preds
        return metrics

    def visualize_features(self, loader, subset_name="test"):
        self.model.eval()
        features_list = []
        labels_list = []
        
        with torch.no_grad():
            for x, y in tqdm(loader, desc="Feature Extraction"):
                x = x.to(self.device, dtype=torch.float32)
                # Ensure labels are on CPU for plotting, don't need them on GPU for forwarding if model doesn't use them (it doesn't)
                
                # Extract features using our new method
                # Check for DataParallel wrapping if parallel=True was used (not currently handled explicitly in model factory but let's be safe)
                if hasattr(self.model, 'module'):
                    feats = self.model.module.extract_features(x)
                else:
                    feats = self.model.extract_features(x)
                
                features_list.extend(feats.cpu().numpy())
                labels_list.extend(y.long().cpu().numpy())
                
        features_arr = np.array(features_list)
        labels_arr = np.array(labels_list)

        #save features and labels to npy files for potential future use
        features_save_dir = os.path.join(self.cfg.output_dir, "features")
        os.makedirs(features_save_dir, exist_ok=True)
        feat_prefix = self.cfg.get(
            "job_name",
            f"{self.cfg.dataset.name}_{self.cfg.model.name}_{self.cfg.method.name}_seed{self.cfg.seed}",
        )
        features_path = os.path.join(features_save_dir, f"{feat_prefix}_{subset_name}_features.npy")
        labels_path = os.path.join(features_save_dir, f"{feat_prefix}_{subset_name}_labels.npy")
        np.save(features_path, features_arr)
        np.save(labels_path, labels_arr)
        print(f"Saved extracted features to {features_path}")
        print(f"Saved labels to {labels_path}")
        
        # Construct filename
        # Dataset, model, seed, method, subset
        file_prefix = f"{self.cfg.dataset.name}_{self.cfg.model.name}_{self.cfg.method.name}_seed{self.cfg.seed}_{subset_name}"
        title_suffix = f"({self.cfg.dataset.name} - {self.cfg.model.name} - {self.cfg.method.name})"
        
        output_dir = os.path.join(self.cfg.output_dir, "visualizations")
        
        save_path = generate_visualizations(features_arr, labels_arr, output_dir, file_prefix, title_suffix)

        if self.use_wandb:
            if os.path.exists(save_path):
                self.wandb.log({"viz/tsne": self.wandb.Image(save_path)})
