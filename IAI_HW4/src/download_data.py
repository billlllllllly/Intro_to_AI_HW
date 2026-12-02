"""Download HW4 data using credentials managed by kagglehub.

In Colab, add KAGGLE_API_TOKEN to Secrets and enable notebook access.
Alternatively, pass login=True to open kagglehub's interactive login.
Never put your token in this module or in notebook source code.
"""

from pathlib import Path

COMPETITION = "hw-4-ai-generated-image-detection"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download_competition(
    output_dir: str | Path | None = None,
    *,
    login: bool = False,
    force_download: bool = False,
) -> Path:
    """Download competition files and return their local directory.

    kagglehub automatically reads Colab Secrets, environment credentials,
    or credentials configured on your machine. Downloads are reused unless
    force_download=True. Login and download happen only when called.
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
            output_dir=str(destination),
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
    return Path(path)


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
