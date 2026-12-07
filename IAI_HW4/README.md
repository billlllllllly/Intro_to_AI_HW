# HW4: AI-generated image detection

Open `src/iai_hw4.ipynb` in Google Colab and run the cells in order.

## Train and compare V2

Set Colab to a GPU runtime. Section 5 defaults to `MODE = "full"` and `STUDY = "single"`.
Choose `"quick"` for a shorter check. Section 6 writes predictions automatically after a full
run. Set `RUNS_DIR` to a mounted Drive folder if you want results to persist between sessions.

| Mode | Training data | Epochs |
| --- | --- | ---: |
| smoke | Small local subset, accepts missing files | 1 |
| quick | About 2,050 images including validation, requires the complete training download | 2 |
| full | 30,600 training and 5,400 validation images | 12 |

Use these commands from `IAI_HW4` for the same workflow outside the notebook.

```bash
python -m pip install -r requirements.txt
python train.py --mode smoke
python train.py --mode full
python inference.py --checkpoint runs/v2/full/saved_models/best_model.pth --output runs/v2/full/submission_labels.csv
```

The CNN trains from scratch with binary cross-entropy, AdamW and cosine learning rate decay.
Each training image supplies a native 160-pixel crop and a wider 240-pixel crop resized
to 160 pixels. Small inputs use the largest available square. Each crop has its own loss.
For validation and inference the model averages the raw scores for the center and four
corners at both scales. Zero or higher predicts AI-generated (1), otherwise real (0).
Inference preserves the template ID order, and the labeled split uses only `train/`.

The three branches use RGB, luminance residuals (3×3 and 7×7 Gaussian smoothing and 2×2
and 4×4 neighboring-pixel differences), and local frequencies (overlapping 8×8 DCT blocks).
The frequency branch drops the mean brightness coefficient. The combined features pass
through four residual blocks and a classifier using spatial means and standard deviations.
Disable individual inputs with e.g. `--features gaussian npr dct` to leave out RGB.

Training samples a random quarter turn and an optional horizontal mirror, covering vertical
flips too. Grayscale conversion (20% of images) and dropping the entire RGB branch (15% of
crops) encourage the use of texture. On 45% of clean images, training adds a degradation.
One fifth of those cases get downsampling then JPEG. The others receive a single random
JPEG, blur or low-resolution transform. Both scales share the same augmentation.
Use `--batch-size 16` if GPU memory is limited. The default is 32 two-crop images.

### Validation and model selection

The seeded split (42) is stratified by label and degradation. Each run saves `config.json`,
`history.csv` and two V2 checkpoints under `saved_models/`.

- `best_model.pth` maximizes the mean of the clean, JPEG, blur and low-resolution accuracies.
  Overall accuracy and then lower validation loss break ties.
- `best_overall.pth` maximizes accuracy on the original validation set, breaking ties by loss.
  In full mode 5,220 validation images are clean, with 60 in each degraded group.

The `paired_*` columns compare the same clean validation images under controlled processing
(clean, JPEG quality 60, blur radius 1, half-resolution, grayscale). Full mode uses 128
images per class and quick mode uses 32. These checks are reported separately and excluded
from model selection. The CSV provides no generator IDs, so these checks measure sensitivity
to processing and color. They cannot isolate transfer to any specific unseen generator.

### Controlled comparisons

Choose a study in section 5 or use `python train.py --mode full --study probability`.
The study settings override only the options under comparison. Each trial restarts from
scratch with the same seed and split, so runtime increases with the number of trials.

| Study | Trials |
| --- | --- |
| `probability` | Degradation probability 0.25, 0.45, 0.65 |
| `severity` | Mild, standard and strong JPEG, blur and downsampling ranges |
| `combined` | Single degradations vs. allowing combined low-resolution and JPEG |
| `rotations` | Horizontal flips alone vs. flips plus random quarter turns |
| `scales` | Native crop alone vs. native plus wider context |
| `color` | Grayscale augmentation and RGB dropout switched off, on separately or together |
| `features` | RGB, RGB+Gaussian, RGB+NPR, RGB+both, residuals+DCT, all branches. RGB dropout is disabled for these comparisons. |

The default output is `runs/v2/<mode>/` for single runs and
`runs/v2/<mode>/studies/<study>/<trial>/` for comparisons. The study's
`comparison.csv` ranks completed trials by the selected validation score. The notebook
uses the leading trial for inference. The prediction file is `submission_labels.csv`
in the selected run folder or its `overall/` subfolder when using the overall checkpoint.
Each new run in the same folder replaces that run's outputs. Use `--run-dir` for a separate run.

To reproduce the original RGB and residual baseline, use `python train.py --model v1 --mode full`.
V1 still uses its original `runs/full/` location. The inference script also reads original
unversioned checkpoints when passed explicitly with `--checkpoint`.

## Download the competition data

1. Push this project to `https://github.com/billlllllllly/Intro_to_AI_HW`.
   The notebook already uses this clone URL and `PROJECT_SUBDIR = "IAI_HW4"`.
   The clone setup assumes a publicly readable repository.
2. Sign in to the Kaggle account you want to use and join
   [the competition](https://www.kaggle.com/competitions/hw-4-ai-generated-image-detection).
   Accept its rules. If it is invitation-only, join through your course invitation first.
3. In [Kaggle API settings](https://www.kaggle.com/settings/api), choose
   **Generate New Token**. This is an API token, not a legacy `kaggle.json` file.
4. In Colab, open **Secrets** (the key icon), create `KAGGLE_API_TOKEN`, paste
   that token as its value, and turn on **Notebook access**. Kagglehub reads it
   automatically. Your Google account and Kaggle account do not need to match.
5. Run the install and download cells. `DATA_DIR` is the downloaded files' directory,
   which defaults to the `IAI_HW4` project root. The downloader copies the contents
   of Kaggle's `public/` folder directly here, so paths are `IAI_HW4/train/`,
   `IAI_HW4/submission/`, and the label CSVs. Existing files are reused unless
   `force_download=True`. Kagglehub keeps its normal cache outside the project.
   Other archives are left as downloaded; inspect the file listing before loading images.

If you prefer an interactive token prompt, run the download cell with
`download_competition(login=True)`. Keep tokens out of source code and cell output.

`UnauthenticatedError` means credentials are missing or not recognized. Check the
secret's name, value, and notebook access; regenerate an invalid or expired token.
A 403 response can mean your token's Kaggle account has not accepted the rules
or has not been granted access. Section 3 pulls the latest code from GitHub into the
Colab checkout. Reopen the notebook from GitHub to pick up changes to its cells.
Colab's local storage is temporary, so a new runtime may need to download again.

The downloader can also be imported locally:

```python
from src.download_data import download_competition

data_dir = download_competition()
```

Or run `python -m src.download_data --login` from this folder after installing
`src/requirements.txt`. Local authentication also supports the `KAGGLE_API_TOKEN`
environment variable or credentials configured through kagglehub.

The project `.gitignore` excludes downloaded data and common credential files.
The notebook is saved with empty outputs. Before publishing an executed notebook,
clear outputs if they contain private information.

References: [Kagglehub authentication and downloads](https://github.com/Kaggle/kagglehub#authenticate).
