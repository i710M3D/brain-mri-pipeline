# Brain MRI Pipeline

A deep learning pipeline for brain MRI slices. It cleans up the image, checks whether the brain looks abnormal,
and outlines the tumor if there is one.

```mermaid
flowchart LR
    A[MRI slice] --> B[Denoiser<br/><i>optional</i>]
    B --> C[Anomaly detector<br/>score + error map]
    B --> D[Tumor segmenter<br/>tumor outline]
```

## How it works

Every slice goes through three models:

1. **Denoiser** (U-Net): removes noise from the FLAIR image. Trained on T2 scans from the IXI dataset.
2. **Anomaly detector** (VAE): learned what healthy brains look like. It tries to rebuild the slice, and the parts
   it can't rebuild well show up as an anomaly score and an error map.
3. **Tumor segmenter** (U-Net): draws the tumor outline. Trained on the Kaggle LGG dataset (110 glioma patients).

Each model expects the image in a slightly different format. `preprocessing.py` takes care of that, so you can
pass in a raw slice.

**Status:** the denoiser is optional and currently turned off. Its trained version (which raised image quality
from 26.7 to 32.4 dB PSNR on its test scans) will be added soon. Until then the pipeline runs without it.

## Results on real MRI

Tested on 16 patients from the LGG dataset that the evaluation keeps aside (536 slices, 192 of them with a tumor), denoiser off.

| What was measured | Result |
|---|---|
| Tumor outline accuracy on tumor slices (Dice) | **0.84** |
| Tumor-free slices where the segmenter wrongly marks a tumor | 61% |
| Anomaly detector: telling tumor from tumor-free slices (AUROC) | 0.30 (not working yet) |

**In short:** the segmenter outlines tumors well, but it also marks tumors on many healthy slices. The anomaly
detector doesn't work on this dataset yet. It reacts to slices from the top and bottom of the head, which look
unusual, rather than to tumors. Retraining both models on LGG (see below) should fix this. Some of these test
patients may have been seen during training, so the 0.84 may be a little optimistic.

**A tumor slice:** the segmenter's outline (red) matches the real tumor (blue), but the anomaly detector calls it normal.
![Pipeline on an LGG tumor slice](results/example_tumor.png)

**A tumor-free slice** near the bottom of the head: the anomaly detector flags it, and the segmenter marks false tumors on the cheeks.
![Pipeline on a tumor-free LGG slice](results/example_healthy.png)

## Getting started

```bash
pip install -r requirements.txt
```

The model weights aren't included in this repository. Put them in a `weights/` folder.

**Run on a slice:**
```bash
python scripts/run_pipeline.py path/to/slice.tif \
    --vae weights/vae_params.pth \
    --unet weights/unet.ckpt \
    --out results/
```
Add `--denoiser weights/best_denoiser.pt` to turn on denoising, and `--device cuda` to use a GPU.

**From Python:**
```python
from mri_pipeline import MRIPipeline

pipe = MRIPipeline.from_checkpoints(None, "weights/vae_params.pth", "weights/unet.ckpt")  # None = no denoiser
result = pipe.run("slice.tif")
print(result.summary())   # anomaly score, abnormal or not, tumor size, ...
```

**Evaluate on the LGG dataset:**
```bash
python scripts/evaluate_pipeline.py --lgg data/kaggle_3m --vae ... --unet ... --out results/
```

**Retrain on LGG:**
```bash
python scripts/train_unet.py --lgg data/kaggle_3m --epochs 50 --batch-size 16
python scripts/train_vae.py --source lgg --data data/kaggle_3m --epochs 75
```

**Run the tests:**
```bash
pytest -q
```

## Project layout

```
mri_pipeline/    the pipeline: models, preprocessing, metrics, figures
scripts/         run, evaluate and train from the command line
tests/           automated tests
results/         evaluation results and example figures
```

## Data

- **IXI** (denoiser): T2 brain scans of healthy subjects.
- **Kaggle LGG MRI Segmentation** (`kaggle_3m`): 110 patients with lower-grade glioma, with tumor masks.

## Limitations

- Works on single 2D slices, not full 3D scans.
- The denoiser was trained on T2 scans and is applied to FLAIR, so its effect should be checked before relying on it.
- This is a research project, not a medical device.

## License

MIT © 2026 Nazim Badache
