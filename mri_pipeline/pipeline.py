# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Inference pipeline: denoise -> VAE anomaly screening -> U-Net tumor segmentation.

The three models were trained separately on three datasets. They are connected only at
inference time, through `preprocessing`, which gives each model the format it was trained on.
"""
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

from . import preprocessing as P
from .models import UNetDenoiser, VAE, UNet
from .weights import load_weights


@dataclass
class PipelineConfig:
    # Which channels of a 3-channel LGG slice to denoise. The denoiser was trained on T2;
    # FLAIR (index 1) is the closest sequence, so it is the default.
    denoise_channels: tuple = (1,)
    use_denoiser: bool = True
    # Channel the VAE looks at (it is single-channel). 1 = FLAIR for LGG slices.
    vae_channel: int = 1
    # Mean absolute reconstruction error above which a slice is flagged abnormal.
    # 0.043 was chosen on LGG validation patients by scripts/evaluate_pipeline.py for the
    # current VAE weights. Re-pick it after retraining the VAE.
    vae_threshold: float = 0.043
    seg_threshold: float = 0.5
    # "gated" (default): run the U-Net only on slices the VAE flags as abnormal.
    # "always": run the U-Net on every slice. Kept available, but not used.
    mode: str = "gated"
    latent_dim: int = 128


@dataclass
class PipelineResult:
    input: np.ndarray            # (256, 256, 3) after preprocessing
    denoised: np.ndarray         # (256, 256, 3) image fed to the U-Net
    vae_input: np.ndarray        # (256, 256)
    vae_recon: np.ndarray        # (256, 256)
    error_map: np.ndarray        # (256, 256) |recon - input| inside the brain
    anomaly_score: float
    is_abnormal: bool
    tumor_prob: np.ndarray       # (256, 256), zeros if the U-Net was skipped
    tumor_mask: np.ndarray       # (256, 256) bool
    segmented: bool
    config: dict = field(default_factory=dict)

    def summary(self):
        return {
            "anomaly_score": round(self.anomaly_score, 5),
            "is_abnormal": self.is_abnormal,
            "segmented": self.segmented,
            "tumor_area_px": int(self.tumor_mask.sum()),
            "tumor_detected": bool(self.tumor_mask.sum() > 0),
        }


class MRIPipeline:
    def __init__(self, denoiser=None, vae=None, unet=None, config=None, device="cpu"):
        self.config = config or PipelineConfig()
        self.device = torch.device(device)
        self.denoiser = (denoiser or UNetDenoiser()).to(self.device).eval()
        self.vae = (vae or VAE(self.config.latent_dim)).to(self.device).eval()
        self.unet = (unet or UNet()).to(self.device).eval()

    @classmethod
    def from_checkpoints(cls, denoiser_path, vae_path, unet_path, config=None, device="cpu"):
        """Load the original checkpoints: best_denoiser.pt, vae_params.pth, the U-Net Lightning .ckpt.

        denoiser_path=None runs without the denoiser: preprocessing -> VAE -> U-Net.
        """
        config = config or PipelineConfig()
        if denoiser_path is None:
            config.use_denoiser = False
        vae = load_weights(VAE(config.latent_dim), vae_path)
        unet = load_weights(UNet(), unet_path)
        pipe = cls(None, vae, unet, config, device)
        # No random-init denoiser left around to be switched on by accident.
        pipe.denoiser = load_weights(UNetDenoiser(), denoiser_path).to(pipe.device).eval() if denoiser_path else None
        return pipe

    def _tensor(self, arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).float().to(self.device)

    @torch.no_grad()
    def denoise(self, img):
        """img: (H, W, 3). Each selected channel goes through the denoiser in its own
        normalization, then is mapped back to the U-Net's intensity scale."""
        out = img.copy()
        if not self.config.use_denoiser:
            return out
        if self.denoiser is None:
            raise RuntimeError("use_denoiser=True but no denoiser checkpoint was loaded")
        for c in self.config.denoise_channels:
            norm, lo_hi = P.percentile_normalize(img[..., c])
            pred = self.denoiser(self._tensor(norm)[None, None])[0, 0].cpu().numpy()
            out[..., c] = np.clip(P.percentile_denormalize(pred, lo_hi), 0.0, 1.0)
        return out

    @torch.no_grad()
    def screen(self, img):
        """VAE anomaly score = mean |recon - input|, as in the original test notebook."""
        gray = self._tensor(img[..., self.config.vae_channel])[None, None]
        x = P.vae_normalize(gray)
        recon, _, _ = self.vae(x)
        x_np, r_np = x[0, 0].cpu().numpy(), recon[0, 0].cpu().numpy()
        error = np.abs(r_np - x_np)
        score = float(error.mean())
        return x_np, r_np, error * P.brain_mask(x_np), score

    @torch.no_grad()
    def segment(self, img):
        x = self._tensor(img).permute(2, 0, 1)[None]
        prob = torch.sigmoid(self.unet(x))[0, 0].cpu().numpy()
        return prob, prob > self.config.seg_threshold

    def run(self, image):
        """image: path or array (H, W) / (H, W, C) with values in [0, 1] (or uint8)."""
        if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
            img = P.load_slice(image)
        else:
            img = np.asarray(image, dtype=np.float32)
            if img.ndim == 2:
                img = img[..., None]
            if img.max() > 1.0:
                img = img / 255.0
        img = P.resize(P.to_three_channels(img), P.PIPELINE_SIZE)

        denoised = self.denoise(img)
        vae_in, recon, error_map, score = self.screen(denoised)
        abnormal = score > self.config.vae_threshold

        run_seg = self.config.mode == "always" or abnormal
        if run_seg:
            prob, mask = self.segment(denoised)
        else:
            prob = np.zeros(img.shape[:2], np.float32)
            mask = np.zeros(img.shape[:2], bool)

        return PipelineResult(img, denoised, vae_in, recon, error_map, score, bool(abnormal),
                              prob, mask, run_seg, asdict(self.config))
