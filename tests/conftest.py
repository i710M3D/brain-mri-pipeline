# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Folder holding clones of the three original repos (for checkpoint-compatibility tests).
ORIGINAL_REPOS = Path(os.environ.get("ORIGINAL_REPOS", ROOT.parent / "gh"))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def lgg_root(tmp_path_factory):
    from mri_pipeline.synthetic import write_lgg_like
    return write_lgg_like(tmp_path_factory.mktemp("lgg"), n_patients=8, slices_per_patient=4)


@pytest.fixture(scope="session")
def checkpoints(tmp_path_factory):
    """Randomly initialised weights saved in the SAME formats as the original projects."""
    from mri_pipeline.models import UNetDenoiser, VAE, UNet
    d = tmp_path_factory.mktemp("weights")
    torch.save(UNetDenoiser().state_dict(), d / "best_denoiser.pt")
    torch.save(VAE(128).state_dict(), d / "vae_params.pth")
    unet_sd = {f"model.{k}": v for k, v in UNet().state_dict().items()}
    torch.save({"state_dict": unet_sd, "epoch": 45}, d / "unet.ckpt")
    return d
