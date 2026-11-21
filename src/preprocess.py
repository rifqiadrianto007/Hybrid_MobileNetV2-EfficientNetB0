from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import argparse
import json
import shutil
from pathlib import Path
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)
RESAMPLE_METHOD = Image.Resampling.LANCZOS
SEED = 42
SPLITS = ("train", "validation", "test")

def center_crop(image: Image.Image, crop_frac: float) -> Image.Image:
    width, height = image.size
    crop_size = max(1, int(min(width, height) * crop_frac))
    left = (width - crop_size) // 2
    top = (height - crop_size) // 2
    return image.crop((left, top, left + crop_size, top + crop_size))

def load_and_resize(path: Path, crop_frac: float) -> Image.Image:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = center_crop(image, crop_frac)
        return image.resize(IMG_SIZE, RESAMPLE_METHOD)

def load_csv(
    manifest_path: Path,
    base_dir: Path,
    output_dir: Path,
    crop_frac: float,
) -> tuple[int, dict[str, int]]:
    manifest = pd.read_csv(manifest_path)
    required_columns = {"image_id", "filepath", "label"}
    missing = required_columns - set(manifest.columns)
    if missing:
        raise ValueError(f"CSV colomns: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for row in manifest.itertuples(index=False):
        source_path = base_dir / Path(row.filepath)
        output_path = output_dir / str(row.label) / f"{row.image_id}.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image = load_and_resize(source_path, crop_frac)
        image.save(output_path, format="PNG")
    class_counts = manifest["label"].value_counts().sort_index().to_dict()
    return len(manifest), class_counts

def verify_processed(manifest_path: Path, output_dir: Path) -> int:
    manifest = pd.read_csv(manifest_path)
    expected_paths = {
        f"{row.label}/{row.image_id}.png"
        for row in manifest.itertuples(index=False)
    }
    actual_paths = {
        path.relative_to(output_dir).as_posix()
        for path in output_dir.rglob("*.png")
    }
    if expected_paths != actual_paths:
        missing_count = len(expected_paths - actual_paths)
        extra_count = len(actual_paths - expected_paths)
        raise AssertionError(
            f"File : {missing_count} missing, {extra_count} extra."
        )
    for relative in sorted(actual_paths):
        path = output_dir / relative
        with Image.open(path) as image:
            if image.size != IMG_SIZE or image.mode != "RGB":
                raise AssertionError(f"Invalid image format ({image.size}, {image.mode}).")
    return len(actual_paths)

def samples(train_dir: Path, output_path: Path) -> None:
    image_paths = sorted(train_dir.rglob("*.png"))
    sample_count = min(12, len(image_paths))
    generator = np.random.default_rng(SEED)
    selected_indices = generator.choice(len(image_paths), size=sample_count, replace=False)
    selected_paths = [image_paths[index] for index in selected_indices]
    columns = 4
    rows = (sample_count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, path in zip(axes, selected_paths):
        with Image.open(path) as image:
            axis.imshow(image)
        axis.set_title(path.parent.name, fontsize=9)
        axis.axis("off")
    for axis in axes[sample_count:]:
        axis.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop-frac", type=float, default=1.0)
    parser.add_argument("--base-dir", type=str, default=None)
    arguments = parser.parse_args()
    return arguments

def get_project_directories(base_dir: Path) -> tuple[Path, Path, Path]:
    split_root = base_dir / "data" / "splits"
    output_root = base_dir / "data" / "processed"
    report_root = base_dir / "reports"
    return split_root, output_root, report_root

def get_split_manifests(split_root: Path) -> dict[str, Path]:
    manifests = {split: split_root / f"{split}.csv" for split in SPLITS}
    missing_manifests = [path for path in manifests.values() if not path.exists()]
    if missing_manifests:
        raise FileNotFoundError(f"{len(missing_manifests)} split CSV are missing.")
    return manifests

def process_splits(
    manifests: dict[str, Path],
    base_dir: Path,
    output_root: Path,
    crop_frac: float,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    counts: dict[str, int] = {}
    class_counts: dict[str, dict[str, int]] = {}
    for split, manifest_path in manifests.items():
        split_output = output_root / split
        counts[split], class_counts[split] = load_csv(
            manifest_path, base_dir, split_output, crop_frac
        )
        verify_processed(manifest_path, split_output)
    return counts, class_counts

def save_preprocess_summary(
    output_root: Path,
    report_root: Path,
    base_dir: Path,
    crop_frac: float,
    counts: dict[str, int],
    class_counts: dict[str, dict[str, int]],
) -> None:
    montage_path = report_root / "figures" / "preprocess_samples.png"
    samples(output_root / "train", montage_path)
    summary = {
        "crop_frac": crop_frac,
        "size": list(IMG_SIZE),
        "resample": "LANCZOS",
        "counts": counts,
        "class_counts": class_counts,
        "samples": montage_path.relative_to(base_dir).as_posix(),
    }
    summary_path = output_root / "preprocess_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

def print_preprocess_summary(counts: dict[str, int]) -> None:
    for split in SPLITS:
        print(f"{split}: {counts[split]}")
    print(f"total: {sum(counts.values())}")

def main() -> None:
    args = parse_arguments()
    base_dir = (
        Path(args.base_dir).resolve()
        if args.base_dir
        else Path(__file__).resolve().parents[1]
    )
    split_root, output_root, report_root = get_project_directories(base_dir)
    manifests = get_split_manifests(split_root)

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    counts, class_counts = process_splits(
        manifests, base_dir, output_root, args.crop_frac
    )
    save_preprocess_summary(
        output_root, report_root, base_dir, args.crop_frac, counts, class_counts
    )
    print_preprocess_summary(counts)

if __name__ == "__main__":
    main()
