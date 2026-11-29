# Brain MRI Pipeline: Denoising → Anomaly Detection → Tumor Segmentation

Three deep learning models, each trained on its own MRI dataset, combined into one inference pipeline:

```mermaid
flowchart LR
    A[MRI slice] --> B[Shared preprocessing<br/>256x256, per-model normalization]
    B --> C[U-Net denoiser<br/>trained on IXI-T2<br/><i>optional</i>]
    C --> D[VAE<br/>anomaly score + error map]
    C --> E[U-Net segmenter<br/>tumor mask]
    D --> F[Result: score, flag,<br/>error map, mask]
    E --> F
```

> **Current status:** the denoiser is optional and currently off. Its trained checkpoint will be added; until
> then the pipeline runs preprocessing → VAE → U-Net. See [Results](#results) for what the other two stages
> do on real LGG data.

| Stage | Model | Training data | Labels needed | Output |
|---|---|---|---|---|
| 1. Denoising | U-Net (L1 loss) | IXI-T2, noisy/clean DICOM pairs (100 healthy subjects) | Clean reference images | Denoised slice |
| 2. Screening | Convolutional VAE | Healthy brain MRI slices | None (healthy scans only) | Anomaly score + error map |
| 3. Segmentation | U-Net (BCE + Dice) | Kaggle LGG (110 patients, FLAIR + T1 pre/post-contrast) | Pixel masks | Tumor mask |

No single public dataset has noisy/clean pairs, healthy scans and tumor masks together, so each model is
trained where its labels exist and the models are connected only at inference time.

## How the three models fit together

Each model was trained with a different input format. `mri_pipeline/preprocessing.py` gives each one exactly what it saw in training:

| | Denoiser | VAE | U-Net segmenter |
|---|---|---|---|
| Channels | 1 | 1 | 3 (pre-contrast, FLAIR, post-contrast) |
| Normalization | clip 1st–99th percentile → [0, 1] | Gaussian blur (k=3) + per-image min-max | uint8 / 255 |
| Size | any (divisible by 8) | **256×256 only** | any (divisible by 16) |

For a 3-channel LGG slice:
1. The slice is resized to 256×256.
2. If a denoiser checkpoint is given, the **FLAIR channel** is denoised. The denoiser was trained on T2, and FLAIR is the closest sequence. Its output is mapped back to the U-Net's intensity scale. Without a checkpoint this step is skipped and the slice passes through unchanged.
3. The VAE scores the FLAIR channel. The score is the mean |reconstruction − input|.
4. The U-Net segments the 3-channel slice, either on every slice (`mode="always"`) or only on slices the VAE flags (`mode="gated"`).

`tests/test_compatibility.py` loads the **original projects' model code** and checks that their weights load
into this pipeline and give identical outputs (it needs clones of the original repos, see [Tests](#usage)).
The original VAE and U-Net checkpoints load unchanged. The trained denoiser checkpoint has not been added yet.

## Fixes compared with the original projects

| Project | Problem | Fix |
|---|---|---|
| VAE | Decoder ends in `Sigmoid`, but the loss used `binary_cross_entropy_with_logits` (sigmoid applied twice) | Plain BCE (`models/vae.py`) |
| VAE | Healthy-scan scores included the images the VAE was trained on; threshold picked by hand on those results | Held-out evaluation; threshold chosen on validation (Youden's J) |
| VAE | "Precision 70.49%" was actually specificity (real precision: 76.1%) | Metrics named correctly (`metrics.py`, with a test) |
| VAE | Random latent sample at test time → non-deterministic scores | Uses the mean μ at inference |
| U-Net | Only tumor slices were used → never learns to predict "no tumor" | Tumor-free slices kept by default |
| U-Net | `TumorSegDataModule(path, 0.8, 32)` passed 32 as `test_size`, leaving validation empty | Named arguments, seeded patient-level split |
| U-Net | Patients split in `os.listdir` order (shuffle happened after the split) | Shuffle with a fixed seed, then split |
| U-Net | Checkpoint monitored `"train-dice"`, a key that was never logged | Monitors `val_dice` + early stopping + LR scheduler |
| U-Net | Soft Dice of an empty mask with an empty prediction ≈ 0 | Smoothed soft Dice for training; hard Dice reported |
| All | Hard-coded Windows paths, no augmentation, `num_workers=0` | CLI arguments, flip augmentation, workers |
| Pipeline | VAE preprocessing built its blur kernel on the CPU, so `--device cuda` crashed | Kernel created on the input's device |

Every fix in the model projects has a test in `tests/test_fixes.py`.

## Results

**Per model (original runs, each on its own dataset):**

| Model | Metric | Result | Note |
|---|---|---|---|
| Denoiser | PSNR / SSIM (validation subjects) | 26.70 → **32.43 dB** / 0.9255 → **0.9711** | Subject-level split |
| VAE | Accuracy / recall / specificity | 75.8% / 80.4% / 70.5% | Optimistic: includes training images, see fixes |
| U-Net | Dice | 0.81 | Tumor slices only, see fixes |

**End to end on real LGG data (original VAE and U-Net checkpoints, no denoiser):**
`scripts/evaluate_pipeline.py` on 16 test patients (536 slices: 192 with tumor, 344 tumor-free), threshold
chosen on 16 validation patients. Output: [`results/metrics.json`](results/metrics.json), [`results/robustness.png`](results/robustness.png).

| Stage | Metric | Result |
|---|---|---|
| VAE | Detection AUROC (tumor vs tumor-free slice) | **0.30**, worse than chance |
| VAE | Recall / specificity at the validation threshold | 96% / 4% (flags almost every slice) |
| U-Net | Dice on tumor slices | **0.84** (median 0.89) |
| U-Net | Tumor-free slices with a false-positive tumor | **209 / 344 (61%)**, median 275 px |
| U-Net | Mean Dice over all slices (empty/empty = 1) | 0.55 |

What this shows:
- **The original VAE does not transfer to LGG.** Tumor slices reconstruct *better* than tumor-free ones (mean error 0.060 vs 0.072).
  The tumor-free LGG slices are mostly at the top and bottom of each volume, which look unlike the VAE's training images, so the score
  likely tracks slice position rather than tumor. Retrain it on tumor-free LGG slices (`train_vae.py --source lgg`).
- **The original U-Net outlines tumors well but predicts tumors that aren't there**, as expected from training on tumor slices only (see fixes).
  Retrain with `train_unet.py`, which keeps tumor-free slices.
- **Read the noise curve with care.** Mean Dice over all slices rises from 0.55 to 0.63 at noise σ=0.05 only because noise suppresses some
  false positives. Dice on tumor slices drops steadily: 0.84 → 0.80 → 0.75 → 0.46 at σ = 0, 0.05, 0.08, 0.12.
- **The test patients may not be unseen.** The original U-Net was trained with a different patient split, which the checkpoint does not record,
  so some of these test patients may have been in its training set. The tumor-slice Dice may be optimistic.

**Tumor slice:** the U-Net mask (red) matches the ground truth (blue), but the VAE scores the slice as normal.
![Pipeline on an LGG tumor slice](results/example_tumor.png)

**Tumor-free slice** from the bottom of the head: the VAE flags it as abnormal and the U-Net marks false tumors on the cheeks.
![Pipeline on a tumor-free LGG slice](results/example_healthy.png)

**Mean Dice over all slices vs added noise.** The peak at σ=0.05 comes from fewer false positives, not better segmentation (see above).
![Segmentation robustness to noise on LGG](results/robustness.png)

**Functional check on synthetic data:** `scripts/demo_synthetic.py` trains small versions of the three models on synthetic
phantoms (not real MRI) on CPU and runs the same evaluation. It shows that the stages work together. Its numbers say nothing about real MRI performance.

| Synthetic check (40 test phantoms) | Result |
|---|---|
| Denoiser, PSNR at noise σ=0.08 | 23.3 → 29.6 dB |
| VAE detection AUROC (threshold chosen on validation) | 0.82 |
| U-Net Dice, clean / σ=0.16 noise | 0.99 / 0.31 |
| Denoiser + U-Net Dice at σ=0.16 | 0.40 |

## Usage

```bash
pip install -r requirements.txt
```

Checkpoints are not included in the repository (`weights/` is git-ignored). Put them in `weights/`.
`--denoiser` is optional everywhere: leave it out to skip denoising. Add `--device cuda` to run on a GPU.

**Run the pipeline on slices:**
```bash
python scripts/run_pipeline.py data/kaggle_3m/TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_12.tif \
    --vae weights/vae_params.pth \
    --unet "weights/best-epoch=45-val_dice=0.8118.ckpt" \
    --out results/
# with denoising: add  --denoiser weights/best_denoiser.pt
```

**From Python:**
```python
from mri_pipeline import MRIPipeline
pipe = MRIPipeline.from_checkpoints(None, "weights/vae_params.pth", "weights/unet.ckpt")  # None = no denoiser
result = pipe.run("slice.tif")
print(result.summary())   # anomaly_score, is_abnormal, tumor_area_px, ...
```

**Evaluate end to end on LGG test patients:**
```bash
python scripts/evaluate_pipeline.py --lgg data/kaggle_3m --vae ... --unet ... --out results/
# add --denoiser ... to also report "Denoiser + U-Net" results
```

**Retrain with the fixes** (recommended: the VAE on tumor-free LGG slices, so both models share one split):
```bash
python scripts/train_unet.py --lgg data/kaggle_3m --epochs 50 --batch-size 16
python scripts/train_vae.py --source lgg --data data/kaggle_3m --epochs 75
```

**Tests:**
```bash
pytest -q
```
The 4 compatibility tests are skipped unless the original repos are cloned into `../gh` or `ORIGINAL_REPOS=/path/to/clones` is set.

## Project structure

```
mri_pipeline/
  models/          denoiser.py, vae.py, unet.py   (same architectures as the original projects)
  preprocessing.py the single place where the three input formats meet
  pipeline.py      MRIPipeline: (optional) denoise -> screen -> segment
  data.py          datasets and fixed patient-level splits
  training.py      Lightning modules with the fixes
  metrics.py       Dice, IoU, detection metrics, validation-based threshold
  visualize.py     result figures, robustness curve
  synthetic.py     synthetic phantoms for tests and the demo
scripts/           run_pipeline.py, evaluate_pipeline.py, train_unet.py, train_vae.py, demo_synthetic.py
tests/             compatibility, fixes, pipeline, scripts
```

## Datasets

- **IXI-T2** (denoiser): IXI dataset, T2-weighted scans of healthy subjects, with noisy/clean pairs.
- **Brain Tumor Data Set** (original VAE training): healthy / tumor brain MRI slices (.jpg/.png).
- **LGG MRI Segmentation** (U-Net): Kaggle `kaggle_3m`, 110 lower-grade glioma patients, FLAIR masks.

## Limitations

- The denoiser is not in the current results. Once its checkpoint is added: it was trained on T2 and is applied to FLAIR, so check its effect with `evaluate_pipeline.py` before relying on it.
- The original VAE weights come from a different dataset than LGG and fail on it (AUROC 0.30). Retrain with `--source lgg` before using the VAE score or `mode="gated"`. The tumor-free LGG slices come from patients who have a tumor on other slices.
- The original U-Net predicts false-positive tumors on 61% of tumor-free slices, and its training split is unknown, so its test Dice may be optimistic. Retrain with `train_unet.py` for a clean, seeded split.
- Slice-level (2D) processing. Research project, not a medical device.
