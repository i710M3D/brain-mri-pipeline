# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Functional check of the pipeline with TRAINED weights, on synthetic phantoms, on CPU.

Trains small versions of the three architectures (fewer channels) for a few hundred steps
on synthetic brain-like phantoms, then runs the same evaluation as evaluate_pipeline.py.
The numbers only show that the pipeline logic works (denoiser -> VAE -> U-Net).
They say nothing about performance on real MRI.

    python scripts/demo_synthetic.py --out results/synthetic_demo
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mri_pipeline import MRIPipeline, PipelineConfig  # noqa: E402
from mri_pipeline import preprocessing as P  # noqa: E402
from mri_pipeline.metrics import best_threshold, detection_metrics, dice  # noqa: E402
from mri_pipeline.models import UNet, UNetDenoiser, VAE, vae_loss  # noqa: E402
from mri_pipeline.synthetic import phantom  # noqa: E402
from mri_pipeline.training import soft_dice  # noqa: E402
from mri_pipeline.visualize import plot_result, plot_robustness  # noqa: E402


def make_set(n, seed0):
    imgs, masks = zip(*(phantom(256, tumor=(i % 2 == 0), seed=seed0 + i) for i in range(n)))
    return np.stack(imgs), np.stack(masks)


def batches(n, bs, steps, rng):
    for _ in range(steps):
        yield rng.choice(n, bs, replace=False)


def train_denoiser(flair, steps, rng):
    model = UNetDenoiser(base=16)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    clean = torch.from_numpy(np.stack([P.percentile_normalize(f)[0] for f in flair]))[:, None]
    for idx in batches(len(clean), 4, steps, rng):
        x = clean[idx]
        sigma = torch.empty(len(idx), 1, 1, 1).uniform_(0.02, 0.12)
        noisy = (x + torch.randn_like(x) * sigma).clamp(0, 1)
        loss = F.l1_loss(model(noisy), x)
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def train_vae(flair_healthy, steps, rng):
    model = VAE(128)
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    x_all = P.vae_normalize(torch.from_numpy(flair_healthy)[:, None])
    for idx in batches(len(x_all), 4, steps, rng):
        x = x_all[idx]
        recon, mu, logvar = model(x)
        loss = vae_loss(recon, x, mu, logvar, beta=0.1)[0]
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def train_unet(imgs, masks, steps, rng):
    model = UNet(base_ch=16)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    x_all = torch.from_numpy(imgs).permute(0, 3, 1, 2)
    y_all = torch.from_numpy(masks.astype(np.float32))[:, None]
    for idx in batches(len(x_all), 4, steps, rng):
        logits = model(x_all[idx])
        loss = F.binary_cross_entropy_with_logits(logits, y_all[idx]) + 1 - soft_dice(logits, y_all[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthetic_demo")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=40)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tr_img, tr_mask = make_set(args.n_train, 0)
    va_img, va_mask = make_set(args.n_test, 10_000)
    te_img, te_mask = make_set(args.n_test, 20_000)
    healthy = tr_img[~tr_mask.any(axis=(1, 2)), :, :, 1]

    den = train_denoiser(tr_img[..., 1], args.steps, rng); print(f"denoiser trained ({time.time()-t0:.0f}s)")
    vae = train_vae(healthy, args.steps, rng); print(f"vae trained ({time.time()-t0:.0f}s)")
    unet = train_unet(tr_img, tr_mask, args.steps, rng); print(f"unet trained ({time.time()-t0:.0f}s)")
    pipe = MRIPipeline(den, vae, unet, PipelineConfig())

    def scores(imgs):
        return np.array([pipe.screen(pipe.denoise(im))[3] for im in imgs])

    va_y, te_y = va_mask.any(axis=(1, 2)).astype(int), te_mask.any(axis=(1, 2)).astype(int)
    thr = best_threshold(scores(va_img), va_y)
    pipe.config.vae_threshold = thr
    report = {"note": "synthetic phantoms, small models, CPU: checks the pipeline logic only",
              "vae_detection": detection_metrics(scores(te_img), te_y, thr), "segmentation": []}

    # Denoising quality on the test FLAIR channel
    sig = 0.08
    psnr_in, psnr_out = [], []
    from skimage.metrics import peak_signal_noise_ratio as psnr
    for k, im in enumerate(te_img):
        noisy = P.add_gaussian_noise(im, sig, seed=k)
        psnr_in.append(psnr(im[..., 1], noisy[..., 1], data_range=1))
        psnr_out.append(psnr(im[..., 1], pipe.denoise(noisy)[..., 1], data_range=1))
    report["denoising_psnr_at_sigma_0.08"] = {"noisy": float(np.mean(psnr_in)), "denoised": float(np.mean(psnr_out))}

    sigmas = [0.0, 0.04, 0.08, 0.12, 0.16]
    curves = {"U-Net only": [], "Denoiser + U-Net": []}
    for s in sigmas:
        for label, use in (("U-Net only", False), ("Denoiser + U-Net", True)):
            pipe.config.use_denoiser = use
            d = []
            for k, (im, gt) in enumerate(zip(te_img, te_mask)):
                x = P.add_gaussian_noise(im, s, seed=k) if s > 0 else im
                d.append(dice(pipe.segment(pipe.denoise(x))[1], gt))
            curves[label].append(float(np.mean(d)))
        report["segmentation"].append({"sigma": s, "dice_unet_only": curves["U-Net only"][-1],
                                       "dice_with_denoiser": curves["Denoiser + U-Net"][-1]})
    pipe.config.use_denoiser = True
    plot_robustness(sigmas, curves, out / "robustness.png")

    tumor_i, healthy_i = int(np.argmax(te_y)), int(np.argmin(te_y))
    noisy_tumor = P.add_gaussian_noise(te_img[tumor_i], 0.08, seed=1)
    plot_result(pipe.run(noisy_tumor), out / "example_tumor_noisy.png", "Synthetic tumor slice + noise", te_mask[tumor_i])
    plot_result(pipe.run(te_img[healthy_i]), out / "example_healthy.png", "Synthetic healthy slice", te_mask[healthy_i])

    report["runtime_s"] = round(time.time() - t0)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
