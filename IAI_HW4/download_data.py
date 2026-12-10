"""Download HW4 data using credentials managed by kagglehub.

In Colab, add KAGGLE_API_TOKEN to Secrets and enable notebook access.
Alternatively, pass login=True to open kagglehub's interactive login.
Never put your token in this module or in notebook source code.
"""

from pathlib import Path
import shutil

COMPETITION = "hw-4-ai-generated-image-detection"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data"  # git-ignored


def download_competition(
    output_dir: str | Path | None = None,
    *,
    login: bool = False,
    force_download: bool = False,
) -> Path:
    """Download competition files and return their local directory.

    kagglehub automatically reads Colab Secrets, environment credentials,
    or credentials configured on your machine. Downloads are reused unless
    force_download=True. The optional public/ wrapper is removed when copying
    data from the Kaggle cache to output_dir (data/ next to this file by default).
    Existing files are reused unless force_download=True.
    Login and download happen only when called.
    """
    import kagglehub
    from kagglehub.exceptions import UnauthenticatedError

    if login:
        kagglehub.login()

    destination = Path(output_dir or DEFAULT_OUTPUT_DIR).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        path = kagglehub.competition_download(
            COMPETITION,
            force_download=force_download,
        )
    except UnauthenticatedError as exc:
        raise RuntimeError(
            "Kaggle authentication is missing. Add KAGGLE_API_TOKEN in Colab's "
            "Secrets panel and enable notebook access, or call "
            "download_competition(login=True) and enter your token in the login "
            "prompt. Use credentials from the Kaggle account that joined the "
            "competition. Your Colab Google account can be different."
        ) from exc
    downloaded = Path(path)
    source = downloaded / "public" if (downloaded / "public").is_dir() else downloaded
    if source.resolve() == destination:
        return destination

    # Reject project-file collisions before copying any downloaded data.
    protected = {".git", ".gitignore", "README.md", "requirements.txt", "saved_models"}
    for entry in source.iterdir():
        if entry.name in protected and (destination / entry.name).exists():
            raise FileExistsError(f"Downloaded data conflicts with project file: {entry.name}")

    for entry in source.rglob("*"):
        target = destination / entry.relative_to(source)
        if entry.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif force_download or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(entry, target)
    return destination


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--login", action="store_true", help="Prompt for a Kaggle token")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    print(download_competition(
        args.output_dir, login=args.login, force_download=args.force_download
    ))
