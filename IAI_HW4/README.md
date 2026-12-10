# HW4: Real vs. AI-Generated Image Detection

A CNN trained from scratch (no pretrained weights) that labels each test image as real (0) or
AI-generated (1). **Kaggle public score: 0.854.**

## Files

| File | Purpose |
| --- | --- |
| `train.py` | Training script (builds the cache, trains, saves `best_model.pth`) |
| `inference.py` | Writes `submission_labels.csv` from a checkpoint |
| `common.py` | Preprocessing, degradations, datasets and the network (`V5Net`) |
| `cache.py` | Converts every training image to the test format once (`train_240.npy`) |
| `saved_models/best_model.pth` | Final model (epoch 22 of 24) with its decision threshold |
| `saved_models/history.csv`, `config.json` | Per-epoch log and settings of that training run |
| `submission_labels.csv` | Final predictions (the 0.854 submission) |
| `HW4_colab.ipynb` | Colab notebook: download data, (re)train, predict |
| `download_data.py` | Downloads the competition data with `kagglehub` |
| `requirements.txt` | Python packages |

## Key observation: the test set has a different format from most training images

| | Test (10,000) | Training JPEGs (32,000) | Training PNGs (4,000) |
| --- | --- | --- | --- |
| Size | 224×224 | Real: ImageNet sizes (500×375 …); SD v1.4: 512×512; ADM: 256×256 | 224×224 |
| Format | PNG | JPEG, quality ≈96 | PNG |
| Degraded | ≈45% | 0% | 30% |

The test images match the standard ImageNet evaluation transform: shorter side resized to 256 px
(PIL bilinear), then a 224×224 center crop. Spectral comparison with the training PNGs confirms
this (bilinear fits 3–8× better than bicubic, Lanczos or cropping alone). The degradations are:

* low resolution: 2× bicubic downsampling, then 2× bicubic upsampling
* blur: Gaussian, σ ≈ 1.0
* JPEG: quality ≈ 60

The degradation parameters were measured on the training PNGs, which carry degradation labels. The
estimated test mix (clean 55%, low-res 19%, JPEG 14%, blur 12%) comes from image statistics of the
unlabeled test images; it only sets the augmentation rate and the validation weights, and no test image is
trained on.

A model trained on the raw training JPEGs learns image size, resampling and JPEG cues (e.g. "512×512
means Stable Diffusion"). The test images don't have those cues, so such models reached 95% validation
accuracy but stayed below 70% on Kaggle.

## Method

1. **Test-format cache** (`cache.py`): every training image goes through the test transform once
   (short side → 256, bilinear). The center 240×240 is stored so training can shift the 224 crop by ±8 px.
2. **Test-rate degradations** (`common.py`): half of the training images get JPEG (q ≈ 62 ± 12),
   blur (σ ≈ 1.0 ± 0.25) or low-res (mostly 2× bicubic) with the parameters above. 10% get a second
   degradation. A light JPEG (q 85–98) on 30% of images of both classes hides the q ≈ 96 re-encoding of the
   training JPEGs. Also random 192 crops, horizontal/vertical flips and 5% grayscale.
3. **Validation on the 4,000 training PNGs**, which are already in test format. Accuracy is weighted by the
   test degradation mix (`acc_mix`), and `best_model.pth` keeps the best epoch.
4. **Training**: AdamW (lr 2e-3, weight decay 0.05), cosine schedule with warm-up, label smoothing 0.05,
   batch 64, 24 epochs, exponential moving average (EMA 0.999) of the weights, mixed precision on GPU.
5. **Prediction**: the full 224 image, averaged with its horizontal mirror.
6. **Decision threshold**: the test set contains two generators that are not in the training data, and the
   model scores many of their images as real. With threshold 0 it labeled only 37.6% of the test set as AI.
   The threshold is lowered to −0.403, the logit that keeps 92% of the real validation PNGs correct. This
   uses training data only and raised the Kaggle score from 0.835 to 0.854.

## Network (`V5Net`, 4.02M parameters, trained from scratch)

```
input 224×224 RGB (training: random 192×192 crops)
├─ RGB, normalized                                          3 channels
└─ fixed high-pass filters (not learned), per color channel:
   image minus its 3×3 Gaussian blur, and a Laplacian       6 channels
        ↓ concatenated: 9 channels
Stem: 3×3 conv → BN → ReLU → 3×3 conv → BN → ReLU            32 ch, 224×224 (no early downsampling)
Residual blocks (3×3 conv-BN-ReLU-3×3 conv-BN + shortcut, ReLU):
  1   32 →  64, stride 2   112×112
  2   64 →  64
  3   64 → 128, stride 2    56×56
  4  128 → 128
  5  128 → 256, stride 2    28×28
  6  256 → 256
  7  256 → 256, stride 2    14×14
Global pooling: mean and standard deviation per channel      512 values
Dropout 0.3 → Linear(512 → 1) → logit (≥ threshold → AI)
```

* Generator traces are tiny pixel-level patterns, so the high-pass inputs expose them directly and the stem
  keeps full resolution.
* Shortcuts that change size use 2×2 average pooling and a 1×1 conv. The last BatchNorm of each residual
  branch starts at zero, so each block starts as an identity.
* All convolutions are weight-standardized (each filter rescaled to zero mean and unit norm). Without this,
  an earlier run's activations grew until they overflowed 16-bit floats at epoch 12 and training collapsed.

## Results (PNG validation, best epoch 22)

| Overall | Weighted by test mix | AUC | Real | Fake | Clean | JPEG | Blur | Low-res |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.938 | 0.918 | 0.986 | 0.953 | 0.923 | 0.978 | 0.888 | 0.818 | 0.830 |

Kaggle: 0.8351 with threshold 0, **0.854** with threshold −0.403 (final).

## Reproduce

```bash
pip install -r requirements.txt
python download_data.py                       # data into ./data (needs a Kaggle token)
# predict with the submitted model (writes submission_labels.csv)
python inference.py --data-dir data
# retrain from scratch (GPU recommended; ~45 min on a Colab T4)
python cache.py --data-dir data --cache-dir cache
python train.py --data-dir data --cache-dir cache --run-dir runs/final --seed 42
python inference.py --data-dir data --checkpoint runs/final/saved_models/best_model.pth
```

On Colab, open `HW4_colab.ipynb` and Run all. GPU training is not bit-exact, so a retrained model will
differ slightly from the submitted one.

## Rules followed

* No pretrained models or weights: every weight is learned from the provided training data.
* The test images are used only for inference (plus the format statistics described above; no labels,
  no training on them).
* Training and validation use only the provided training data.
