# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline
import numpy as np
import pytest
import torch

from mri_pipeline import MRIPipeline, PipelineConfig
from mri_pipeline import preprocessing as P
from mri_pipeline.synthetic import phantom


@pytest.fixture(scope="module")
def pipe():
    torch.manual_seed(0)
    return MRIPipeline()


def test_runs_on_three_channel_slice(pipe):
    img, _ = phantom(256, tumor=True, seed=1)
    res = pipe.run(img)
    assert res.denoised.shape == (256, 256, 3)
    assert res.vae_recon.shape == res.error_map.shape == res.tumor_mask.shape == (256, 256)
    assert res.tumor_mask.dtype == bool and res.segmented
    assert 0.0 <= res.denoised.min() and res.denoised.max() <= 1.0
    assert np.isfinite(res.anomaly_score)


def test_resizes_and_handles_grayscale_and_uint8(pipe):
    img, _ = phantom(200, tumor=False, seed=2)
    res = pipe.run((img[..., 1] * 255).astype(np.uint8))   # 200x200, 1 channel, uint8
    assert res.input.shape == (256, 256, 3)


def test_runs_from_tif_file(pipe, lgg_root):
    path = next(p for p in sorted(lgg_root.rglob("*.tif")) if not p.name.endswith("_mask.tif"))
    res = pipe.run(path)
    assert res.input.shape == (256, 256, 3)


def test_only_selected_channels_are_denoised(pipe):
    img, _ = phantom(256, seed=3)
    out = pipe.denoise(img)
    assert np.array_equal(out[..., 0], img[..., 0]) and np.array_equal(out[..., 2], img[..., 2])
    assert not np.array_equal(out[..., 1], img[..., 1])


def test_denoiser_can_be_disabled():
    p = MRIPipeline(config=PipelineConfig(use_denoiser=False))
    img, _ = phantom(256, seed=4)
    assert np.array_equal(p.denoise(img), img)


def test_gated_mode_skips_unet_on_normal_slices():
    p = MRIPipeline(config=PipelineConfig(mode="gated", vae_threshold=1e9))
    res = p.run(phantom(256, seed=5)[0])
    assert not res.is_abnormal and not res.segmented and res.tumor_mask.sum() == 0
    p.config.vae_threshold = -1.0
    res = p.run(phantom(256, seed=5)[0])
    assert res.is_abnormal and res.segmented


def test_inference_is_deterministic(pipe):
    img, _ = phantom(256, seed=6)
    a, b = pipe.run(img), pipe.run(img)
    assert a.anomaly_score == b.anomaly_score
    assert np.array_equal(a.tumor_mask, b.tumor_mask)


def test_from_checkpoints_in_original_formats(checkpoints):
    p = MRIPipeline.from_checkpoints(checkpoints / "best_denoiser.pt", checkpoints / "vae_params.pth",
                                     checkpoints / "unet.ckpt")
    assert p.run(phantom(256, seed=7)[0]).summary().keys() >= {"anomaly_score", "tumor_area_px"}


def test_vae_rejects_wrong_size():
    from mri_pipeline.models import VAE
    with pytest.raises(ValueError):
        VAE().eval()(torch.rand(1, 1, 128, 128))


def test_percentile_round_trip():
    x = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    n, lo_hi = P.percentile_normalize(x)
    back = P.percentile_denormalize(n, lo_hi)
    inside = (x >= lo_hi[0]) & (x <= lo_hi[1])
    assert np.allclose(back[inside], x[inside], atol=1e-5)


def test_vae_normalize_matches_original_style():
    t = torch.rand(2, 1, 256, 256) * 0.5 + 0.2
    out = P.vae_normalize(t)
    assert out.shape == t.shape
    assert torch.allclose(out.flatten(1).min(1).values, torch.zeros(2), atol=1e-6)
    assert torch.allclose(out.flatten(1).max(1).values, torch.ones(2), atol=1e-4)


def test_from_checkpoints_without_denoiser(checkpoints):
    p = MRIPipeline.from_checkpoints(None, checkpoints / "vae_params.pth", checkpoints / "unet.ckpt")
    assert p.denoiser is None and not p.config.use_denoiser
    res = p.run(phantom(256, seed=8)[0])
    assert np.array_equal(res.denoised, res.input)
    p.config.use_denoiser = True
    with pytest.raises(RuntimeError):
        p.denoise(res.input)


def test_gated_is_the_default_mode():
    assert PipelineConfig().mode == "gated"
