"""
Layer-unfreezing ablation trainer.

Extends base Trainer, overriding setup_biot_spt and setup_cbramod_spt so that
the number of backbone layers unfrozen during Step-Up Pretraining (SPT) is
controlled by cfg.method.spt_unfreeze_layers:

    "last1"  – last layer only
                 BIOT:    biot.transformer.layers.layers.3  + prediction
                 CBraMod: encoder.layers.11                 + proj_out
    "last2"  – last two layers
                 BIOT:    biot.transformer.layers.layers.{2,3} + prediction
                 CBraMod: encoder.layers.{10,11}              + proj_out
    "all"    – entire backbone unfrozen (full SPT fine-tuning)
"""

import os
import sys

root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_path)

from trainer import Trainer


class LayerAblationTrainer(Trainer):
    """Trainer with configurable SPT layer unfreezing depth."""

    def _spt_unfreeze_mode(self):
        return self.cfg.method.get("spt_unfreeze_layers", "last1")

    # ------------------------------------------------------------------
    # BIOT SPT setup
    # ------------------------------------------------------------------
    def setup_biot_spt(self):
        """
        Call the parent to get weights loaded + last-1-layer unfrozen,
        then extend unfreezing according to spt_unfreeze_layers.
        """
        spt_model = super().setup_biot_spt()   # handles last1 + prediction
        mode = self._spt_unfreeze_mode()

        if mode == "last1":
            # already handled by parent
            pass

        elif mode == "last2":
            # additionally unfreeze layer 2 (depth=4 → layers 0-3)
            added = []
            for name, param in spt_model.named_parameters():
                if "biot.transformer.layers.layers.2" in name:
                    param.requires_grad = True
                    added.append(name)
            for n in added:
                print(f"✓ Layer ablation (last2) BIOT - additionally unfrozen: {n}")

        elif mode == "all":
            for param in spt_model.parameters():
                if param.is_floating_point():
                    param.requires_grad = True
            print("✓ Layer ablation (all) BIOT - entire backbone unfrozen for SPT")

        else:
            raise ValueError(
                f"Unknown spt_unfreeze_layers='{mode}'. "
                "Expected 'last1', 'last2', or 'all'."
            )

        # Print updated trainable-param count
        trainable = sum(
            p.numel() for p in spt_model.parameters() if p.requires_grad
        )
        frozen = sum(
            p.numel() for p in spt_model.parameters() if not p.requires_grad
        )
        print(
            f"[BIOT SPT layer={mode}] trainable={trainable:,}  frozen={frozen:,}"
        )
        return spt_model

    # ------------------------------------------------------------------
    # CBraMod SPT setup
    # ------------------------------------------------------------------
    def setup_cbramod_spt(self):
        """
        Call the parent to get weights loaded + last-1-layer unfrozen,
        then extend unfreezing according to spt_unfreeze_layers.
        """
        spt_model = super().setup_cbramod_spt()  # handles last1 + proj_out
        mode = self._spt_unfreeze_mode()

        if mode == "last1":
            # already handled by parent
            pass

        elif mode == "last2":
            # additionally unfreeze layer 10 (n_layer=12 → layers 0-11)
            added = []
            for name, param in spt_model.named_parameters():
                if "encoder.layers.10" in name:
                    param.requires_grad = True
                    added.append(name)
            for n in added:
                print(f"✓ Layer ablation (last2) CBraMod - additionally unfrozen: {n}")

        elif mode == "all":
            for param in spt_model.parameters():
                if param.is_floating_point():
                    param.requires_grad = True
            print("✓ Layer ablation (all) CBraMod - entire backbone unfrozen for SPT")

        else:
            raise ValueError(
                f"Unknown spt_unfreeze_layers='{mode}'. "
                "Expected 'last1', 'last2', or 'all'."
            )

        # Print updated trainable-param count
        trainable = sum(
            p.numel() for p in spt_model.parameters() if p.requires_grad
        )
        frozen = sum(
            p.numel() for p in spt_model.parameters() if not p.requires_grad
        )
        print(
            f"[CBraMod SPT layer={mode}] trainable={trainable:,}  frozen={frozen:,}"
        )
        return spt_model
