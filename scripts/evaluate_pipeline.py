# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""End-to-end evaluation on held-out LGG patients (the only dataset with masks).

Reports:
  1. VAE detection (tumor vs tumor-free slice): AUROC, plus metrics at a threshold picked on
     the VALIDATION patients (never on test).
  2. U-Net segmentation: mean Dice / IoU over all test slices, healthy slices included,
     with and without the denoiser.
  3. Noise robustness: Dice vs added noise level, with and without the denoiser.

Example:
    python scripts/evaluate_pipeline.py --lgg data/kaggle_3m --vae ... --unet ... [--denoiser ...]

Without --denoiser, only the "U-Net only" results are computed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mri_pipeline import MRIPipeline, PipelineConfig  # noqa: E402
from mri_pipeline import preprocessing as P  # noqa: E402
from mri_pipeline.data import lgg_patients, lgg_slices, split_patients  # noqa: E402
from mri_pipeline.metrics import best_threshold, detection_metrics, dice, iou  # noqa: E402
from mri_pipeline.visualize import plot_robustness, plot_result  # noqa: E402


def score_slices(pipe, items):
    scores, labels = [], []
    for img_path, _, has_tumor in items:
        img = P.resize(P.load_slice(img_path))
        scores.append(pipe.screen(pipe.denoise(img))[3])
        labels.append(int(has_tumor))
    return np.array(scores), np.array(labels)


def seg_scores(pipe, items, sigma=0.0, use_denoiser=True, seed=0):
    restore = pipe.config.use_denoiser
    pipe.config.use_denoiser = use_denoiser
    d, j = [], []
    for k, (img_path, mask_path, _) in enumerate(items):
        img = P.resize(P.load_slice(img_path))
        if sigma > 0:
            img = P.add_gaussian_noise(img, sigma, seed=seed + k)
        gt = P.resize(P.load_slice(mask_path))[..., 0] > 0.5
        x = pipe.denoise(img)
        # Same rule as MRIPipeline.run: in gated mode, slices the VAE calls normal are not segmented.
        if pipe.config.mode == "gated" and pipe.screen(x)[3] <= pipe.config.vae_threshold:
            pred = np.zeros_like(gt)
        else:
            _, pred = pipe.segment(x)
        d.append(dice(pred, gt))
        j.append(iou(pred, gt))
    pipe.config.use_denoiser = restore
    return float(np.mean(d)), float(np.mean(j))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lgg", required=True, help="Folder with one sub-folder per LGG patient")
    ap.add_argument("--denoiser", default=None, help="Optional. Omit to evaluate without the denoiser")
    ap.add_argument("--vae", required=True)
    ap.add_argument("--unet", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--sigmas", default="0,0.02,0.05,0.08,0.12")
    ap.add_argument("--max-slices", type=int, default=None, help="Limit test slices for a quick run")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pipe = MRIPipeline.from_checkpoints(args.denoiser, args.vae, args.unet, PipelineConfig(), args.device)

    # Same patient-level split as scripts/train_unet.py, so test patients are unseen.
    _, val_p, test_p = split_patients(lgg_patients(args.lgg), seed=args.seed)
    val_items, test_items = lgg_slices(args.lgg, val_p), lgg_slices(args.lgg, test_p)
    if args.max_slices:
        val_items, test_items = val_items[: args.max_slices], test_items[: args.max_slices]

    use_dn = args.denoiser is not None
    report = {"denoiser_used": use_dn, "n_val_slices": len(val_items), "n_test_slices": len(test_items),
              "test_patients": test_p}

    # 1. VAE detection
    val_s, val_y = score_slices(pipe, val_items)
    test_s, test_y = score_slices(pipe, test_items)
    thr = best_threshold(val_s, val_y) if len(set(val_y)) == 2 else pipe.config.vae_threshold
    report["vae_detection"] = detection_metrics(test_s, test_y, thr)
    # Gate the U-Net with the threshold chosen on validation (segmentation and example figures below).
    pipe.config.vae_threshold = float(thr)
    report["mode"] = pipe.config.mode

    # 2 + 3. Segmentation with / without denoiser, across noise levels
    sigmas = [float(s) for s in args.sigmas.split(",")]
    curves = {"U-Net only": [], "Denoiser + U-Net": []} if use_dn else {"U-Net only": []}
    report["segmentation"] = []
    for s in sigmas:
        d0, j0 = seg_scores(pipe, test_items, s, use_denoiser=False)
        curves["U-Net only"].append(d0)
        row = {"sigma": s, "dice_unet_only": d0, "iou_unet_only": j0}
        if use_dn:
            d1, j1 = seg_scores(pipe, test_items, s, use_denoiser=True)
            curves["Denoiser + U-Net"].append(d1)
            row.update(dice_with_denoiser=d1, iou_with_denoiser=j1)
        report["segmentation"].append(row)
    plot_robustness(sigmas, curves, out / "robustness.png")

    # Example figures: first tumor slice and first healthy slice
    for label, flag in (("tumor", True), ("healthy", False)):
        match = next((it for it in test_items if it[2] == flag), None)
        if match:
            gt = P.resize(P.load_slice(match[1]))[..., 0]
            plot_result(pipe.run(match[0]), out / f"example_{label}.png", Path(match[0]).stem, gt)

    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "test_patients"}, indent=2))


if __name__ == "__main__":
    main()
