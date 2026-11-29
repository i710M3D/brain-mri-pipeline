# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Datasets for (re)training, with the split and filtering bugs of the original projects fixed.

Fixes:
- Patients are shuffled with a fixed seed BEFORE splitting (the original shuffled after,
  so the split followed os.listdir order).
- Split fractions and batch size are separate, named arguments (the original call
  `TumorSegDataModule(path, 0.8, 32)` passed 32 as test_size, leaving validation empty).
- Tumor-free slices are kept by default, so the U-Net learns to predict empty masks.
- Image-folder splits are seeded.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import load_slice, percentile_normalize


def split_patients(patients, val_frac=0.15, test_frac=0.15, seed=2025):
    patients = sorted(patients)
    random.Random(seed).shuffle(patients)
    n = len(patients)
    n_test = max(1, round(n * test_frac)) if test_frac > 0 else 0
    n_val = max(1, round(n * val_frac)) if val_frac > 0 else 0
    test = patients[:n_test]
    val = patients[n_test:n_test + n_val]
    train = patients[n_test + n_val:]
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    return train, val, test


def lgg_patients(root):
    return sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root, p)))


def lgg_slices(root, patients):
    """List (image_path, mask_path, has_tumor) for the given patients."""
    import tifffile
    items = []
    for patient in patients:
        folder = Path(root) / patient
        for img_path in sorted(folder.glob("*.tif")):
            if img_path.name.endswith("_mask.tif"):
                continue
            mask_path = img_path.with_name(img_path.stem + "_mask.tif")
            if mask_path.exists():
                has_tumor = bool(tifffile.imread(str(mask_path)).max() > 0)
                items.append((str(img_path), str(mask_path), has_tumor))
    return items


class LGGSegmentationDataset(Dataset):
    """3-channel LGG slices + binary masks for the U-Net."""

    def __init__(self, items, include_empty=True, augment=False):
        self.items = items if include_empty else [it for it in items if it[2]]
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, mask_path, _ = self.items[idx]
        image = load_slice(img_path)                         # (H, W, 3) in [0, 1]
        mask = (load_slice(mask_path)[..., :1] > 0.5).astype(np.float32)
        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).permute(2, 0, 1)
        if self.augment:
            if random.random() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < 0.5:
                image, mask = image.flip(-2), mask.flip(-2)
        return image, mask


class LGGHealthySliceDataset(Dataset):
    """Tumor-free LGG slices (one channel) for training the VAE on the same data as the U-Net.
    Caveat: these come from patients who have a tumor on other slices."""

    def __init__(self, items, channel=1, transform=None):
        self.items = [it for it in items if not it[2]]
        self.channel = channel
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img = load_slice(self.items[idx][0])[..., self.channel]
        x = torch.from_numpy(img)[None]
        return self.transform(x) if self.transform else x


class ImageFolderDataset(Dataset):
    """The original VAE data: a folder of .jpg/.png slices, read as grayscale."""

    def __init__(self, files, transform=None):
        self.files = list(files)
        self.transform = transform

    @staticmethod
    def list_files(root):
        return sorted(str(p) for p in Path(root).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        from PIL import Image
        img = np.asarray(Image.open(self.files[idx]).convert("L"), dtype=np.float32) / 255.0
        x = torch.from_numpy(img)[None]
        return self.transform(x) if self.transform else x


def seeded_split(items, fractions=(0.7, 0.15, 0.15), seed=2025):
    items = sorted(items)
    random.Random(seed).shuffle(items)
    n = len(items)
    a = round(n * fractions[0])
    b = a + round(n * fractions[1])
    return items[:a], items[a:b], items[b:]


class IXIPairDataset(Dataset):
    """Noisy/clean IXI-T2 DICOM pairs for the denoiser (as in the original notebook)."""

    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        noisy, clean = self.pairs[idx][:2]
        n = percentile_normalize(load_slice_raw(noisy))[0]
        c = percentile_normalize(load_slice_raw(clean))[0]
        return torch.from_numpy(n)[None], torch.from_numpy(c)[None]


def load_slice_raw(path):
    import pydicom
    ds = pydicom.dcmread(str(path))
    img = ds.pixel_array.astype(np.float32)
    return img * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))
