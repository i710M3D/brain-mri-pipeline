# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""The pipeline models must accept the ORIGINAL projects' weights and give identical outputs.

Instantiates the original classes straight from the original repos' source files.
"""
import importlib.util
import json
import sys

import pytest
import torch
from torch import nn

from conftest import ORIGINAL_REPOS
from mri_pipeline.models import UNetDenoiser, VAE, UNet
from mri_pipeline.weights import load_weights


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _denoiser_from_notebook():
    nb = ORIGINAL_REPOS / "MRI-Image-Denoiser" / "denoising-kaggle-notebook (1).ipynb"
    cells = json.loads(nb.read_text())["cells"]
    src = next("".join(c["source"]) for c in cells if "class UNetDenoiser" in "".join(c["source"]))
    ns = {"torch": torch, "nn": nn}
    exec(src, ns)  # the notebook's own model definition
    return ns["UNetDenoiser"]


needs_originals = pytest.mark.skipif(not ORIGINAL_REPOS.exists(), reason="original repos not cloned")


@needs_originals
def test_denoiser_weights_and_outputs_match(tmp_path):
    orig = _denoiser_from_notebook()(base=32).eval()
    torch.save(orig.state_dict(), tmp_path / "best_denoiser.pt")
    new = load_weights(UNetDenoiser(), tmp_path / "best_denoiser.pt").eval()
    x = torch.rand(2, 1, 256, 256)
    assert torch.allclose(orig(x), new(x), atol=1e-6)


@needs_originals
def test_vae_weights_and_outputs_match(tmp_path):
    mod = _load_module(ORIGINAL_REPOS / "Brain-Tumor-Detection-VAE" / "Model" / "models.py", "orig_vae")
    orig = mod.VAE(latent_dim=128).eval()
    torch.save(orig.state_dict(), tmp_path / "vae_params.pth")   # what the notebook saved
    new = load_weights(VAE(128), tmp_path / "vae_params.pth").eval()
    x = torch.rand(2, 1, 256, 256)
    mu_o, lv_o = orig.encode(x)
    mu_n, lv_n = new.encode(x)
    assert torch.allclose(mu_o, mu_n, atol=1e-6) and torch.allclose(lv_o, lv_n, atol=1e-6)
    assert torch.allclose(orig.decode(mu_o), new.decode(mu_n), atol=1e-6)


@needs_originals
def test_unet_lightning_checkpoint_loads(tmp_path):
    mod = _load_module(ORIGINAL_REPOS / "Brain-Tumor-Segmentation" / "src" / "models.py", "orig_seg")
    orig = mod.TumorSegmenter().eval()
    # Same structure as a Lightning .ckpt: {"state_dict": {"model.conv1...": ...}, ...}
    torch.save({"state_dict": orig.state_dict(), "epoch": 45}, tmp_path / "best.ckpt")
    new = load_weights(UNet(), tmp_path / "best.ckpt").eval()
    x = torch.rand(1, 3, 256, 256)
    assert torch.allclose(orig(x), new(x), atol=1e-5)


@needs_originals
def test_real_lightning_checkpoint_with_hparams_loads(tmp_path):
    """A checkpoint written by pytorch_lightning itself (hyper-parameters included)."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, TensorDataset
    mod = _load_module(ORIGINAL_REPOS / "Brain-Tumor-Segmentation" / "src" / "models.py", "orig_seg2")
    model = mod.TumorSegmenter(base_ch=64)
    ds = TensorDataset(torch.rand(2, 3, 64, 64), (torch.rand(2, 1, 64, 64) > 0.5).float())
    trainer = pl.Trainer(max_steps=1, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model, DataLoader(ds, batch_size=2))
    trainer.save_checkpoint(tmp_path / "real.ckpt")
    new = load_weights(UNet(), tmp_path / "real.ckpt").eval()
    model.eval()
    x = torch.rand(1, 3, 64, 64)
    assert torch.allclose(model(x), new(x), atol=1e-5)
