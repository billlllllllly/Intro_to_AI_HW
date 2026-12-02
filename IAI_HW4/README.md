# HW4: AI-generated image detection

Open `src/iai_hw4.ipynb` in Google Colab and run the cells in order.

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
or has not been granted access. Re-cloning does not refresh an existing checkout;
use a fresh Colab runtime or update the checkout deliberately after publishing changes.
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
