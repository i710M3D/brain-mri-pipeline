# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Each bug found in the review has a test that would have caught it."""
import numpy as np
import torch
import torch.nn.functional as F

from mri_pipeline.data import LGGSegmentationDataset, lgg_patients, lgg_slices, split_patients
from mri_pipeline.metrics import detection_metrics, dice, best_threshold
from mri_pipeline.models import VAE, vae_loss
from mri_pipeline.training import hard_dice, soft_dice


def test_vae_loss_is_plain_bce_on_sigmoid_output():
    vae = VAE().eval()
    x = torch.rand(2, 1, 256, 256)
    recon, mu, logvar = vae(x)
    _, rec, _ = vae_loss(recon, x, mu, logvar)
    expected = F.binary_cross_entropy(recon, x, reduction="sum") / 2
    buggy = F.binary_cross_entropy_with_logits(recon, x, reduction="sum") / 2  # original: double sigmoid
    assert torch.isclose(rec, expected)
    assert not torch.isclose(rec, buggy)


def test_split_is_shuffled_seeded_and_disjoint():
    patients = [f"P{i:03d}" for i in range(110)]
    a = split_patients(patients, seed=1)
    b = split_patients(list(reversed(patients)), seed=1)
    assert a == b                                   # independent of os.listdir order
    train, val, test = a
    assert len(val) > 0 and len(test) > 0           # original call left validation empty
    assert len(set(train) | set(val) | set(test)) == 110
    assert test != sorted(patients)[-len(test):]    # not just the last patients in listing order


def test_empty_slices_kept_by_default(lgg_root):
    items = lgg_slices(lgg_root, lgg_patients(lgg_root))
    full = LGGSegmentationDataset(items)
    tumor_only = LGGSegmentationDataset(items, include_empty=False)
    assert len(full) > len(tumor_only) > 0
    x, y = full[0]
    assert x.shape == (3, 256, 256) and y.shape == (1, 256, 256) and set(y.unique().tolist()) <= {0.0, 1.0}


def test_detection_metrics_name_specificity_correctly():
    # Confusion matrix from the original VAE notebook: [[1467, 614], [476, 1951]]
    labels = np.array([0] * 2081 + [1] * 2427)
    preds_score = np.array([0.0] * 1467 + [1.0] * 614 + [0.0] * 476 + [1.0] * 1951)
    m = detection_metrics(preds_score, labels, threshold=0.5)
    assert round(m["specificity"] * 100, 2) == 70.49   # what the notebook called "precision"
    assert round(m["precision"] * 100, 1) == 76.1      # the real precision
    assert round(m["recall"] * 100, 2) == 80.39
    assert round(m["accuracy"] * 100, 2) == 75.82


def test_dice_handles_empty_masks():
    empty = np.zeros((8, 8), bool)
    assert dice(empty, empty) == 1.0
    full = np.ones((8, 8), bool)
    assert dice(full, empty) == 0.0
    logits = torch.full((1, 1, 8, 8), -10.0)
    target = torch.zeros(1, 1, 8, 8)
    assert hard_dice(logits, target) == 1.0
    assert soft_dice(logits, target) > 0.9   # original soft Dice gave ~0 here


def test_threshold_from_validation():
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])
    t = best_threshold(scores, labels)
    assert detection_metrics(scores, labels, t - 1e-9)["accuracy"] == 1.0
