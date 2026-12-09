"""Create a Kaggle id,label CSV using the best validation checkpoint."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from src.cnn import FEATURES, batch_scores, build_model
from src.image_data import ImagePatches, make_loader, read_samples


PROJECT = Path(__file__).resolve().parent


@torch.inference_mode()
def predict(data_dir, checkpoint, output, batch_size=None, workers=2):
    template = data_dir / "submission_labels.csv"
    if output.resolve() == template.resolve():
        raise ValueError("Choose a separate output path so the input submission template is preserved.")
    samples = read_samples(data_dir, "submission")  # Keeps and validates every template ID.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Checkpoints from the original notebook predate the model and view settings.
    version = saved.get("model", "v1")
    model = build_model(version, saved.get("features", FEATURES), saved.get("rgb_drop", 0.0))
    model.load_state_dict(saved["model_state"])
    model.to(device).eval()
    adaptive = version == "v3"
    dataset = ImagePatches(samples, saved["patch_size"], context_scale=saved.get("context_scale", 1.0),
                           adaptive=adaptive)
    if batch_size is None:
        batch_size = max(1, 60 // dataset.views)
    loader = make_loader(dataset, batch_size, workers, device, adaptive=adaptive)

    print(f"Predicting {len(samples):,} images on {device} with {version}, epoch {saved['epoch']}, "
          f"up to {dataset.views} crops per image.", flush=True)
    predictions = []
    for step, (crops, ids) in enumerate(loader, 1):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits, _ = batch_scores(model, crops, device)
        logits = logits.cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model score while generating predictions.")
        labels = (logits >= 0).long().tolist()
        predictions.extend(zip(ids, labels))
        if step % 200 == 0:
            print(f"  predicted {len(predictions):,}/{len(samples):,}", flush=True)
    if [image_id for image_id, _ in predictions] != [s.image_id for s in samples]:
        raise RuntimeError("Prediction IDs differ from the submission template.")

    output.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", newline="", delete=False)
    temp = Path(file.name)
    try:
        with file:
            writer = csv.writer(file)
            writer.writerow(["id", "label"])
            writer.writerows(predictions)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {len(predictions):,} predictions to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT)
    parser.add_argument("--checkpoint", type=Path, help="Default: the full V2 run, falling back to V1")
    parser.add_argument("--output", type=Path, help="Default: submission_labels.csv in the selected run")
    parser.add_argument("--batch-size", type=int, help="Images per batch. Defaults to about 60 crops.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if (args.batch_size is not None and args.batch_size < 1) or args.workers < 0:
        parser.error("Use batch size >= 1 and workers >= 0.")
    if args.checkpoint is None:
        v2 = PROJECT / "runs/v2/full/saved_models/best_model.pth"
        v1 = PROJECT / "runs/full/saved_models/best_model.pth"
        args.checkpoint = v1 if v1.is_file() and not v2.is_file() else v2
    if args.output is None:
        folder = args.checkpoint.parent
        args.output = (folder.parent if folder.name == "saved_models" else folder) / "submission_labels.csv"
    predict(args.data_dir, args.checkpoint, args.output, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
