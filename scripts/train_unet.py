# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Retrain the segmentation U-Net on LGG with the fixes applied.

Fixes vs. the original notebook: seeded patient-level split, named split/batch arguments,
tumor-free slices included, flip augmentation, checkpoint monitors `val_dice` (the original
monitored "train-dice", a key that was never logged), early stopping, LR scheduler.

Example:
    python scripts/train_unet.py --lgg data/kaggle_3m --epochs 50 --batch-size 16
"""
import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mri_pipeline.data import LGGSegmentationDataset, lgg_patients, lgg_slices, split_patients  # noqa: E402
from mri_pipeline.training import SegmentationModule  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lgg", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--tumor-only", action="store_true", help="Reproduce the original setup (not recommended)")
    ap.add_argument("--out", default="checkpoints/unet")
    ap.add_argument("--fast-dev-run", action="store_true")
    args = ap.parse_args(argv)

    pl.seed_everything(args.seed)
    train_p, val_p, test_p = split_patients(lgg_patients(args.lgg), seed=args.seed)
    print(f"patients: train={len(train_p)} val={len(val_p)} test={len(test_p)}")
    inc = not args.tumor_only
    train_ds = LGGSegmentationDataset(lgg_slices(args.lgg, train_p), include_empty=inc, augment=True)
    val_ds = LGGSegmentationDataset(lgg_slices(args.lgg, val_p), include_empty=inc)

    kw = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0)
    ckpt = ModelCheckpoint(dirpath=args.out, monitor="val_dice", mode="max", save_top_k=1,
                           filename="unet-{epoch:02d}-{val_dice:.4f}")
    trainer = pl.Trainer(max_epochs=args.epochs, accelerator="auto", fast_dev_run=args.fast_dev_run,
                         callbacks=[ckpt, EarlyStopping(monitor="val_dice", mode="max", patience=8)],
                         log_every_n_steps=10)
    trainer.fit(SegmentationModule(lr=args.lr), DataLoader(train_ds, shuffle=True, **kw), DataLoader(val_ds, **kw))
    print("best checkpoint:", ckpt.best_model_path)


if __name__ == "__main__":
    main()
