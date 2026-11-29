# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Shared preprocessing: the single place where the three models' input formats meet.

Each model was trained with its own normalization, so each gets exactly what it saw
in training:

| Model     | Trained on            | Channels | Normalization                          | Size        |
|-----------|-----------------------|----------|----------------------------------------|-------------|
| Denoiser  | IXI-T2 (DICOM)        | 1        | clip to 1st-99th percentile, -> [0, 1] | any, /8     |
| VAE       | Brain Tumor Data Set  | 1        | Gaussian blur (k=3) + per-image min-max| 256x256 only|
| U-Net     | Kaggle LGG (.tif)     | 3        | uint8 / 255                            | any, /16    |
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PIPELINE_SIZE = 256
LGG_CHANNELS = ("pre-contrast", "FLAIR", "post-contrast")


def load_slice(path):
    """Read one MRI slice as float32 (H, W, C) in [0, 1]. Supports .tif, .png/.jpg, .dcm."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        import tifffile
        img = tifffile.imread(str(path)).astype(np.float32)
    elif suffix == ".dcm":
        import pydicom
        ds = pydicom.dcmread(str(path))
        img = ds.pixel_array.astype(np.float32)
        img = img * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))
    else:
        from PIL import Image
        img = np.asarray(Image.open(path)).astype(np.float32)
    if img.ndim == 2:
        img = img[..., None]
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))
    img = img[..., :3]
    hi = img.max()
    if hi > 1.0:
        img = img / (255.0 if hi <= 255 else hi)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def to_three_channels(img):
    """The U-Net needs 3 channels. A single-channel scan is repeated (a fallback: results degrade)."""
    if img.shape[-1] == 3:
        return img
    if img.shape[-1] == 1:
        return np.repeat(img, 3, axis=-1)
    raise ValueError(f"Unsupported channel count: {img.shape[-1]}")


def resize(img, size=PIPELINE_SIZE):
    """(H, W, C) -> (size, size, C) with bilinear interpolation."""
    if img.shape[:2] == (size, size):
        return img
    t = torch.from_numpy(img).permute(2, 0, 1)[None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t[0].permute(1, 2, 0).numpy()


# ---- Denoiser normalization (IXI notebook) ----
def percentile_normalize(channel, lo_pct=1, hi_pct=99):
    """Returns the normalized channel and (lo, hi) to map the result back."""
    lo, hi = np.percentile(channel, (lo_pct, hi_pct))
    if hi <= lo:
        return np.zeros_like(channel, dtype=np.float32), (float(lo), float(hi))
    return ((np.clip(channel, lo, hi) - lo) / (hi - lo)).astype(np.float32), (float(lo), float(hi))


def percentile_denormalize(channel, lo_hi):
    lo, hi = lo_hi
    return (channel * (hi - lo) + lo).astype(np.float32)


# ---- VAE normalization (VAE notebook: GaussianBlur(3, sigma 0.1-0.3) + min-max) ----
def gaussian_blur(t, sigma=0.2, kernel_size=3):
    """t: (B, 1, H, W). Fixed sigma = middle of the training range, so inference is deterministic."""
    ax = torch.arange(kernel_size, dtype=t.dtype, device=t.device) - (kernel_size - 1) / 2
    k1 = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    k2 = (k1[:, None] * k1[None, :])[None, None]
    return F.conv2d(F.pad(t, [kernel_size // 2] * 4, mode="reflect"), k2)


def vae_normalize(t):
    """t: (B, 1, 256, 256) in [0, 1] -> blurred, per-image min-max normalized."""
    t = gaussian_blur(t)
    flat = t.flatten(1)
    lo = flat.min(dim=1).values.view(-1, 1, 1, 1)
    hi = flat.max(dim=1).values.view(-1, 1, 1, 1)
    return (t - lo) / (hi - lo + 1e-8)


def brain_mask(gray, threshold=0.05):
    """Rough foreground mask, so the background does not dominate the VAE error map."""
    return (gray > threshold).astype(np.float32)


def add_gaussian_noise(img, sigma, seed=None):
    """For robustness tests: additive Gaussian noise, clipped to [0, 1]."""
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0.0, sigma, img.shape), 0.0, 1.0).astype(np.float32)
