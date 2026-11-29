# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Retrain the VAE with the loss fix.

Two data sources:
  --source lgg     tumor-free FLAIR slices of the LGG TRAIN patients (recommended: same data
                   and split as the U-Net, so both can be compared on the same test patients)
  --source folder  the original "Healthy" image folder (seeded 70/15/15 split)

Example:
    python scripts/train_vae.py --source lgg --data data/kaggle_3m --epochs 75
"""
import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch.nn.functional as F
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mri_pipeline.data import (ImageFolderDataset, LGGHealthySliceDataset, lgg_patients,  # noqa: E402
                               lgg_slices, seeded_split, split_patients)
from mri_pipeline.models import VAE_INPUT_SIZE  # noqa: E402
from mri_pipeline.preprocessing import vae_normalize  # noqa: E402
from mri_pipeline.training import VAEModule  # noqa: E402


def vae_transform(x):
    x = F.interpolate(x[None], size=(VAE_INPUT_SIZE, VAE_INPUT_SIZE), mode="bilinear", align_corners=False)
    return vae_normalize(x)[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["lgg", "folder"], default="lgg")
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--latent-dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", default="checkpoints/vae")
    ap.add_argument("--fast-dev-run", action="store_true")
    args = ap.parse_args(argv)

    pl.seed_everything(args.seed)
    if args.source == "lgg":
        train_p, val_p, _ = split_patients(lgg_patients(args.data), seed=args.seed)
        train_ds = LGGHealthySliceDataset(lgg_slices(args.data, train_p), transform=vae_transform)
        val_ds = LGGHealthySliceDataset(lgg_slices(args.data, val_p), transform=vae_transform)
    else:
        tr, va, _ = seeded_split(ImageFolderDataset.list_files(args.data), seed=args.seed)
        train_ds, val_ds = ImageFolderDataset(tr, vae_transform), ImageFolderDataset(va, vae_transform)
    print(f"healthy slices: train={len(train_ds)} val={len(val_ds)}")

    kw = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0)
    ckpt = ModelCheckpoint(dirpath=args.out, monitor="val_loss", mode="min", save_top_k=1,
                           filename="vae-{epoch:02d}-{val_loss:.2f}")
    trainer = pl.Trainer(max_epochs=args.epochs, accelerator="auto", fast_dev_run=args.fast_dev_run,
                         callbacks=[ckpt, EarlyStopping(monitor="val_loss", patience=10)], log_every_n_steps=10)
    trainer.fit(VAEModule(args.latent_dim, args.lr), DataLoader(train_ds, shuffle=True, **kw), DataLoader(val_ds, **kw))
    print("best checkpoint:", ckpt.best_model_path)


if __name__ == "__main__":
    main()
