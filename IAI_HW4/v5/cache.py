"""Build the test-domain training cache once: (N, 240, 240, 3) uint8 + meta.csv.

Each training image is resized (short side 256, PIL bilinear) and its center 240x240
is stored, so training can take 224 crops with +-8 px jitter around the exact
test crop. Images that are already 224x224 are stored unchanged (reflect-padded).
"""

from __future__ import annotations

import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from common import CACHE_SIZE, read_samples, to_cache_image

_ARR = None


def _init(path, n):
    global _ARR
    _ARR = np.load(path, mmap_mode="r+")
    assert _ARR.shape[0] == n


def _work(job):
    idx, path, label = job
    with Image.open(path) as im:
        size = im.size
        arr, native = to_cache_image(im)
    _ARR[idx] = arr
    gen = "real" if label == 0 else ("native224" if native else {(512, 512): "sd", (256, 256): "adm"}.get(size, "other"))
    return idx, native, size, gen


def build_cache(data_dir: Path, cache_dir: Path, workers: int | None = None) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    arr_path, meta_path = cache_dir / "train_240.npy", cache_dir / "meta.csv"
    if arr_path.exists() and meta_path.exists():
        print(f"Cache found in {cache_dir}")
        return
    samples = read_samples(data_dir, "train")
    n = len(samples)
    tmp = cache_dir / "train_240.tmp.npy"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, CACHE_SIZE, CACHE_SIZE, 3))
    del arr
    workers = workers or max(1, (os.cpu_count() or 2))
    rows = [None] * n
    jobs = [(i, str(s.path), s.label) for i, s in enumerate(samples)]
    print(f"Caching {n:,} training images with {workers} processes -> {arr_path}", flush=True)
    with Pool(workers, initializer=_init, initargs=(str(tmp), n)) as pool:
        for k, (idx, native, size, gen) in enumerate(pool.imap_unordered(_work, jobs, chunksize=64), 1):
            s = samples[idx]
            rows[idx] = [idx, s.image_id, s.label, s.degradation, int(native), size[0], size[1],
                         s.path.suffix.lower(), gen]
            if k % 4000 == 0:
                print(f"  {k:,}/{n:,}", flush=True)
    os.replace(tmp, arr_path)
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "id", "label", "degradation", "native224", "orig_w", "orig_h", "ext", "gen"])
        w.writerows(rows)
    print("Cache complete.", flush=True)


def load_meta(cache_dir: Path) -> dict[str, np.ndarray]:
    with (cache_dir / "meta.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {
        "id": np.array([r["id"] for r in rows]),
        "label": np.array([int(r["label"]) for r in rows]),
        "degradation": np.array([r["degradation"] for r in rows]),
        "native": np.array([r["native224"] == "1" for r in rows]),
        "ext": np.array([r["ext"] for r in rows]),
        "gen": np.array([r["gen"] for r in rows]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    build_cache(a.data_dir, a.cache_dir, a.workers)
