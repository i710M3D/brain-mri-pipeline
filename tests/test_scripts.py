# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Smoke tests: training and evaluation scripts run end to end on synthetic LGG-like data."""
import json
import subprocess
import sys

from conftest import ROOT


def _run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def test_train_unet_fast_dev_run(lgg_root, tmp_path):
    out = _run("scripts/train_unet.py", "--lgg", lgg_root, "--fast-dev-run", "--workers", "0",
               "--batch-size", "2", "--out", tmp_path)
    assert "patients: train=" in out


def test_train_vae_fast_dev_run_on_lgg(lgg_root, tmp_path):
    out = _run("scripts/train_vae.py", "--source", "lgg", "--data", lgg_root, "--fast-dev-run",
               "--workers", "0", "--batch-size", "2", "--out", tmp_path)
    assert "healthy slices: train=" in out


def test_run_pipeline_cli(lgg_root, checkpoints, tmp_path):
    img = next(p for p in sorted(lgg_root.rglob("*.tif")) if not p.name.endswith("_mask.tif"))
    _run("scripts/run_pipeline.py", img, "--denoiser", checkpoints / "best_denoiser.pt",
         "--vae", checkpoints / "vae_params.pth", "--unet", checkpoints / "unet.ckpt", "--out", tmp_path)
    assert (tmp_path / f"{img.stem}.png").exists()
    assert "tumor_area_px" in json.loads((tmp_path / f"{img.stem}.json").read_text())


def test_evaluate_pipeline(lgg_root, checkpoints, tmp_path):
    _run("scripts/evaluate_pipeline.py", "--lgg", lgg_root, "--denoiser", checkpoints / "best_denoiser.pt",
         "--vae", checkpoints / "vae_params.pth", "--unet", checkpoints / "unet.ckpt",
         "--out", tmp_path, "--sigmas", "0,0.05")
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert "auroc" in report["vae_detection"]
    assert len(report["segmentation"]) == 2
    assert (tmp_path / "robustness.png").exists() and (tmp_path / "example_tumor.png").exists()


def test_scripts_without_denoiser(lgg_root, checkpoints, tmp_path):
    img = next(p for p in sorted(lgg_root.rglob("*.tif")) if not p.name.endswith("_mask.tif"))
    _run("scripts/run_pipeline.py", img, "--vae", checkpoints / "vae_params.pth",
         "--unet", checkpoints / "unet.ckpt", "--out", tmp_path)
    assert (tmp_path / f"{img.stem}.png").exists()
    _run("scripts/evaluate_pipeline.py", "--lgg", lgg_root, "--vae", checkpoints / "vae_params.pth",
         "--unet", checkpoints / "unet.ckpt", "--out", tmp_path, "--sigmas", "0,0.05")
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["denoiser_used"] is False
    assert all("dice_with_denoiser" not in row for row in report["segmentation"])
