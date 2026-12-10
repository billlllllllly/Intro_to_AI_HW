# HW4 V5: AI-generated image detection

## Why earlier versions scored below 70% on Kaggle

The test set and most of the training set come in different formats:

| | Test (10,000) | Training JPEGs (32,000) | Training PNGs (4,000) |
| --- | --- | --- | --- |
| Size | 224×224 | Real: ImageNet sizes (500×375 …); SD: 512×512; ADM: 256×256 | 224×224 |
| Format | PNG | JPEG q≈96 (real `.jpeg`, fake `.jpg`) | PNG |
| Degraded | ≈40–45% | 0% | 30% (1,200) |

The test images were made with the standard ImageNet evaluation transform: shorter side resized
to 256 px with PIL bilinear interpolation, then a 224×224 center crop. Spectral matching against
the training PNGs confirms this pipeline (bilinear fits 3–8× better than bicubic, Lanczos or a crop alone). The degradations are:

* low-res: 2× bicubic downsampling, then 2× bicubic upsampling (exact match of the period-2 pixel pattern)
* blur: Gaussian, σ≈1.0
* JPEG: quality≈60

V1–V3 trained on native-resolution crops of the JPEGs, so they learned image size, resampling
and JPEG cues that the test set does not contain. That explains 95% validation accuracy alongside
a Kaggle score below 70%.

## What V5 does

1. **Test-domain cache** (`cache.py`): every training image goes through the test transform once.
   The center 240×240 is stored so training can jitter the 224 crop by ±8 px.
2. **Test-rate degradations** (`common.py`): 50% of clean images get JPEG (q≈62±12), blur (σ≈1.0±0.25)
   or low-res (mostly 2× bicubic) at the parameters measured above. 10% get a second degradation. A light
   JPEG (q 85–98) on 30% of images of both classes hides the q≈96 re-encoding of the training JPEGs.
3. **Model** (`V5Net`, trained from scratch, about 4M parameters at width 32): fixed high-pass inputs (Gaussian residual and
   Laplacian, per the TA tips) next to RGB, and a full-resolution stem with no early stride, so high-frequency
   traces survive. It has four residual stages and mean+std global pooling. It trains on random 192 crops and
   predicts on the full 224 image, averaged with a horizontal flip.
4. **Validation on the 4,000 test-format PNGs**, weighted by the estimated test degradation mix
   (`acc_mix`). `--holdout-gen adm|sd` removes one generator from training and reports accuracy
   on it, as a proxy for the two unseen test generators.
5. AdamW, cosine schedule, label smoothing 0.05, weight EMA, AMP on GPU.

No pretrained weights. The test images are used for inference only.

### V5.1 (after the first Kaggle score, 0.8206)

* The V5.0 run diverged at epoch 12: conv outputs grew to variance ~3×10⁶, overflowed float16 under
  mixed precision and turned the BatchNorm running statistics into NaN. The 0.8206 submission came from
  epoch 11 of 24. V5.1 uses weight-standardized convolutions (activations stay bounded whatever the weight norm),
  pools in fp32, and skips any non-finite batch while restoring the BatchNorm statistics.
* `--train-on-png` adds the 4,000 test-format PNGs to training for a final fit and keeps the last epoch.
* `inference.py --real-acc 0.92` lowers the decision threshold until 92% of the real validation PNGs remain
  correct. It is chosen from training data only. The 0.8206 submission labeled 37% of test images as AI, so
  missed fakes rather than false alarms dominate the errors.

## Reproduce

```bash
pip install torch numpy pillow
python cache.py --data-dir <dir with train/ and train_labels.csv> --cache-dir cache
python train.py --data-dir <data> --cache-dir cache --run-dir runs/v5
python inference.py --data-dir <data> --checkpoint runs/v5/saved_models/best_model.pth --output submission_labels.csv
```

On Colab, open `HW4_V5_colab.ipynb` and Run all on a GPU runtime.
