# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Convolutional VAE for unsupervised anomaly detection on brain MRI.

Attribute names match the original Brain-Tumor-Detection-VAE project, so
`vae_params.pth` loads unchanged. Input must be (B, 1, 256, 256) in [0, 1]:
the dense layers are sized for a 32x32 feature map after three stride-2 convs.

Fix vs. the original: the decoder ends with a Sigmoid, so the reconstruction
loss must be plain binary cross-entropy. The original used
`binary_cross_entropy_with_logits`, which applied a second sigmoid.
"""
import torch
from torch import nn
import torch.nn.functional as F

VAE_INPUT_SIZE = 256


class VAE(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
        )
        self.flatten = nn.Flatten()
        self.encoder_lin = nn.Sequential(
            nn.Linear(128 * 32 * 32, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        self.decoder_lin = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 512), nn.ReLU(),
            nn.Linear(512, 128 * 32 * 32), nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder_lin(self.flatten(self.encoder_conv(x)))
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z):
        h = self.decoder_lin(z).view(-1, 128, 32, 32)
        return self.decoder_conv(h)

    def forward(self, x):
        if x.shape[-2:] != (VAE_INPUT_SIZE, VAE_INPUT_SIZE):
            raise ValueError(f"VAE expects {VAE_INPUT_SIZE}x{VAE_INPUT_SIZE} input, got {tuple(x.shape[-2:])}")
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=1.0):
    """Per-image ELBO loss. `recon` is already a probability (decoder ends in Sigmoid)."""
    batch = x.size(0)
    recon_loss = F.binary_cross_entropy(recon, x, reduction="sum") / batch
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
    return recon_loss + beta * kl, recon_loss, kl
