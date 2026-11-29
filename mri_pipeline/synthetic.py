# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Synthetic brain-like phantoms in the Kaggle LGG folder layout, for tests and demos only.

These are NOT real MRI: an elliptical "brain" with texture and, optionally, a bright blob
"tumor". They let the code paths (loading, preprocessing, pipeline, training, evaluation)
run without the real datasets.
"""
from pathlib import Path

import numpy as np


def phantom(size=256, tumor=True, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size - 0.5
    a, b = rng.uniform(0.33, 0.40), rng.uniform(0.38, 0.45)
    brain = ((xx / a) ** 2 + (yy / b) ** 2) < 1
    base = brain * (0.45 + 0.1 * np.sin(12 * xx) * np.cos(9 * yy))
    ventricles = ((xx / 0.06) ** 2 + ((yy + 0.02) / 0.12) ** 2) < 1
    base = np.where(ventricles, 0.15, base)
    mask = np.zeros((size, size), bool)
    if tumor:
        cx, cy = rng.uniform(-0.18, 0.18, 2)
        r = rng.uniform(0.05, 0.10)
        mask = (((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2) & brain
    channels = []
    for gain in (0.9, 1.0, 0.8):          # pre-contrast, FLAIR, post-contrast
        ch = base * gain + rng.normal(0, 0.01, base.shape) * brain
        ch = np.where(mask, 0.9, ch)
        channels.append(np.clip(ch, 0, 1))
    img = np.stack(channels, -1).astype(np.float32)
    return img, mask


def write_lgg_like(root, n_patients=6, slices_per_patient=6, size=256, seed=0):
    import tifffile
    root = Path(root)
    k = 0
    for p in range(n_patients):
        folder = root / f"TCGA_SYN_{p:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        for s in range(slices_per_patient):
            img, mask = phantom(size, tumor=(s % 2 == 0), seed=seed + k)
            k += 1
            name = f"TCGA_SYN_{p:03d}_{s + 1}"
            tifffile.imwrite(str(folder / f"{name}.tif"), (img * 255).astype(np.uint8))
            tifffile.imwrite(str(folder / f"{name}_mask.tif"), (mask * 255).astype(np.uint8))
    return root
