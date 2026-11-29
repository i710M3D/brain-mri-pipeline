# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Lightning wrappers for retraining the U-Net and the VAE with the fixes applied.

Checkpoints saved from these modules load with `load_weights(..., strip_prefix="model.")`.
"""
import pytorch_lightning as pl
import torch
from torch import nn

from .models import UNet, VAE, vae_loss


def soft_dice(logits, target, eps=1.0):
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    total = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    # eps in numerator AND denominator: an empty mask with an empty prediction scores 1, not 0.
    return ((2 * inter + eps) / (total + eps)).mean()


def hard_dice(logits, target, threshold=0.5):
    pred = (torch.sigmoid(logits) > threshold).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return torch.where(total == 0, torch.ones_like(total), 2 * inter / total.clamp(min=1)).mean()


class SegmentationModule(pl.LightningModule):
    def __init__(self, lr=1e-3, base_ch=64):
        super().__init__()
        self.save_hyperparameters()
        self.model = UNet(3, 1, base_ch)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage):
        x, y = batch
        logits = self(x)
        loss = self.bce(logits, y) + (1 - soft_dice(logits, y))
        self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        # Reported metric: Dice on thresholded masks, not the soft training Dice.
        self.log(f"{stage}_dice", hard_dice(logits, y), prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        self._step(batch, "val")

    def test_step(self, batch, _):
        self._step(batch, "test")

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "monitor": "val_dice"}}


class VAEModule(pl.LightningModule):
    def __init__(self, latent_dim=128, lr=1e-3, beta=1.0):
        super().__init__()
        self.save_hyperparameters()
        self.model = VAE(latent_dim)

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage):
        recon, mu, logvar = self(batch)
        loss, rec, kl = vae_loss(recon, batch, mu, logvar, self.hparams.beta)
        self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(f"{stage}_recon", rec, on_epoch=True, on_step=False)
        self.log(f"{stage}_kl", kl, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
