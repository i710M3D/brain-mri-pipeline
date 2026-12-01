# Brain MRI Pipeline

You give it a brain MRI slice. It cleans the image, decides whether something looks wrong, and if so, outlines the tumor.

```mermaid
flowchart LR
    A[MRI slice] --> B[Denoiser<br/><i>optional</i>]
    B --> C[Anomaly detector]
    C -->|looks abnormal| D[Tumor segmenter]
    C -->|looks normal| E[No tumor]
```

## How it works

The slice passes through three models, one after the other:

1. **Denoiser (U-Net).** Removes noise from the image. It's optional and off for now.
2. **Anomaly detector (VAE).** It has only seen healthy brains, so it tries to redraw the slice as a healthy one. Wherever it fails, something unusual is probably there. That gives an anomaly score and a map of the suspicious areas.
3. **Tumor segmenter (U-Net).** Draws the tumor outline. It only runs on slices the anomaly detector flagged. The rest are reported as "no tumor".

Each model expects its input in a slightly different format. `preprocessing.py` handles that, so you can pass in a raw slice.

## Quick start

```bash
pip install -r requirements.txt
```

The model weights aren't in this repository. Put them in a `weights/` folder, then run:

```bash
python scripts/run_pipeline.py path/to/slice.tif \
    --vae weights/vae_params.pth \
    --unet weights/unet.ckpt \
    --out results/
```

Add `--denoiser weights/best_denoiser.pt` to turn on denoising, or `--device cuda` to use a GPU.

Or from Python:

```python
from mri_pipeline import MRIPipeline

pipe = MRIPipeline.from_checkpoints(None, "weights/vae_params.pth", "weights/unet.ckpt")
result = pipe.run("slice.tif")
print(result.summary())
```

## Project layout

```
mri_pipeline/    the models, preprocessing and the pipeline itself
scripts/         run, train and evaluate from the command line
tests/           tests (run with: pytest -q)
```

## Data

- **IXI**: brain scans of healthy people, used for the denoiser.
- **Kaggle LGG MRI Segmentation**: 110 patients with lower-grade glioma and their tumor masks, used for the segmenter.

## Good to know

- It works on single 2D slices, not full 3D scans.
- This is a research project, not a medical tool.

## License

MIT © 2026 Nazim Badache
