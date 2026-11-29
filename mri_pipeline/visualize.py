# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_result(result, out_path, title=None, gt_mask=None):
    """One row: input FLAIR, denoised, VAE reconstruction, VAE error map, U-Net mask overlay."""
    flair_in = result.input[..., 1]
    flair_dn = result.denoised[..., 1]
    panels = [
        (flair_in, "Input (FLAIR)", "gray"),
        (flair_dn, "Denoised" if result.config.get("use_denoiser", True) else "No denoiser (= input)", "gray"),
        (result.vae_recon, "VAE reconstruction", "gray"),
        (result.error_map, f"VAE error map\nscore={result.anomaly_score:.4f}"
                           f" ({'abnormal' if result.is_abnormal else 'normal'})", "magma"),
    ]
    n = len(panels) + 1 + (gt_mask is not None)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    for ax, (img, t, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(t, fontsize=9)
    ax = axes[len(panels)]
    ax.imshow(flair_dn, cmap="gray")
    ax.imshow(np.ma.masked_where(~result.tumor_mask, result.tumor_mask), cmap="autumn", alpha=0.6)
    ax.set_title(f"U-Net mask ({int(result.tumor_mask.sum())} px)" if result.segmented else "U-Net skipped",
                 fontsize=9)
    if gt_mask is not None:
        axes[-1].imshow(flair_in, cmap="gray")
        axes[-1].imshow(np.ma.masked_where(gt_mask == 0, gt_mask), cmap="winter", alpha=0.6)
        axes[-1].set_title("Ground truth", fontsize=9)
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_robustness(sigmas, curves, out_path):
    """curves: {label: [dice per sigma]}"""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, values in curves.items():
        ax.plot(sigmas, values, marker="o", label=label)
    ax.set_xlabel("Added Gaussian noise (sigma)")
    ax.set_ylabel("Mean Dice")
    ax.set_title("Segmentation robustness to noise")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
