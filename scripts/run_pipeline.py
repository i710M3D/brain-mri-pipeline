# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Run the full pipeline on one or more slices and save a figure + JSON summary per slice.

Example:
    python scripts/run_pipeline.py data/TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_12.tif \
        --vae weights/vae_params.pth --unet "weights/best-epoch=45-val_dice=0.8118.ckpt" --out results/

Add --denoiser weights/best_denoiser.pt to denoise the FLAIR channel first (optional).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mri_pipeline import MRIPipeline, PipelineConfig  # noqa: E402
from mri_pipeline.visualize import plot_result  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--denoiser", default=None, help="Optional. Omit to run without the denoiser")
    ap.add_argument("--vae", required=True)
    ap.add_argument("--unet", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--mode", choices=["gated", "always"], default=PipelineConfig.mode,
                    help="gated (default): segment only slices the VAE flags")
    ap.add_argument("--vae-threshold", type=float, default=PipelineConfig.vae_threshold)
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = PipelineConfig(mode=args.mode, vae_threshold=args.vae_threshold, use_denoiser=not args.no_denoise and args.denoiser is not None)
    pipe = MRIPipeline.from_checkpoints(args.denoiser, args.vae, args.unet, cfg, args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        res = pipe.run(path)
        stem = Path(path).stem
        plot_result(res, out / f"{stem}.png", title=stem)
        (out / f"{stem}.json").write_text(json.dumps(res.summary(), indent=2))
        print(stem, res.summary())


if __name__ == "__main__":
    main()
