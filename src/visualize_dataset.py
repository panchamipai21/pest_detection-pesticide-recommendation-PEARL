# src/visualize_dataset.py
"""
Visualize dataset counts, image size stats and sample images.

Usage:
  # Visualize balanced dataset (preferred)
  python src\visualize_dataset.py --balanced

  # Visualize original (pre-balanced) dataset
  python src\visualize_dataset.py --original

  # Show both side-by-side (original vs balanced)
  python src\visualize_dataset.py --both
"""

import os
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import random
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIG_TRAIN = PROJECT_ROOT / "processed_data" / "train"
ORIG_VAL = PROJECT_ROOT / "processed_data" / "val"
BAL_TRAIN = PROJECT_ROOT / "processed_data" / "train_balanced"
BAL_VAL = PROJECT_ROOT / "processed_data" / "val_balanced"

OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def count_images_per_class(directory: Path):
    class_counts = {}
    if not directory.exists():
        return class_counts
    for cls in sorted(os.listdir(directory)):
        cls_path = directory / cls
        if cls_path.is_dir():
            count = sum(1 for f in os.listdir(cls_path) if f.lower().endswith(IMAGE_EXTS))
            class_counts[cls] = count
    return class_counts


def plot_counts_two(train_counts_a, val_counts_a, title_a,
                    train_counts_b=None, val_counts_b=None, title_b=None,
                    save_path=None, figsize=(18,6)):
    # Use keys union for consistent ordering
    keys = sorted(set(list(train_counts_a.keys()) + (list(train_counts_b.keys()) if train_counts_b else [])))
    x = np.arange(len(keys))

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    train_vals = [train_counts_a.get(k, 0) for k in keys]
    val_vals = [val_counts_a.get(k, 0) for k in keys]

    ax.bar(x - 0.15, train_vals, width=0.3, label=f"train ({title_a})", color="skyblue")
    ax.bar(x + 0.15, val_vals, width=0.3, label=f"val ({title_a})", color="salmon", alpha=0.8)

    if train_counts_b is not None and val_counts_b is not None:
        # stacked bars for B on top (smaller width)
        train_vals_b = [train_counts_b.get(k, 0) for k in keys]
        val_vals_b = [val_counts_b.get(k, 0) for k in keys]
        ax.plot(x, train_vals_b, marker='o', linestyle='--', label=f"train ({title_b})", color='navy')
        ax.plot(x, val_vals_b, marker='x', linestyle='--', label=f"val ({title_b})", color='darkred')

    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=90, fontsize=8)
    ax.set_ylabel("Number of images")
    ax.set_title("Dataset class distribution")
    ax.legend(loc="upper right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print("Saved counts plot to:", save_path)
    plt.show()
    plt.close(fig)


def image_size_stats(directory: Path, sample_limit=2000):
    sizes = []
    checked = 0
    if not directory.exists():
        print("Directory not found for size stats:", directory)
        return None

    for cls in sorted(os.listdir(directory)):
        cls_path = directory / cls
        if cls_path.is_dir():
            for fname in os.listdir(cls_path):
                if not fname.lower().endswith(IMAGE_EXTS):
                    continue
                try:
                    with Image.open(cls_path / fname) as im:
                        sizes.append(im.size)  # (width, height)
                except Exception:
                    pass
                checked += 1
                if checked >= sample_limit:
                    break
    if not sizes:
        print("No images found for size stats in:", directory)
        return None

    arr = np.array(sizes)
    widths, heights = arr[:,0], arr[:,1]
    stats = {
        "count_checked": len(sizes),
        "width_min": int(widths.min()),
        "width_max": int(widths.max()),
        "width_mean": float(widths.mean()),
        "height_min": int(heights.min()),
        "height_max": int(heights.max()),
        "height_mean": float(heights.mean()),
    }
    print("Image size stats:", stats)
    return stats


def save_counts_csv(train_counts, val_counts, filename):
    path = OUT_DIR / filename
    keys = sorted(set(list(train_counts.keys()) + list(val_counts.keys())))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "train_count", "val_count"])
        for k in keys:
            writer.writerow([k, train_counts.get(k, 0), val_counts.get(k, 0)])
    print("Saved counts table to:", path)
    return path


def sample_images_grid(directory: Path, n_images=25, size=(128,128), seed=42, save_path=None):
    """Pick up to n_images randomly across classes and create a grid image"""
    random.seed(seed)
    files = []
    if not directory.exists():
        print("Directory for samples not found:", directory)
        return None
    for cls in sorted(os.listdir(directory)):
        cls_path = directory / cls
        if cls_path.is_dir():
            for f in os.listdir(cls_path):
                if f.lower().endswith(IMAGE_EXTS):
                    files.append((cls, cls_path / f))

    if not files:
        print("No image files found to sample")
        return None

    picks = random.sample(files, min(n_images, len(files)))
    cols = int(np.ceil(np.sqrt(len(picks))))
    rows = int(np.ceil(len(picks)/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
    axes = axes.flatten()
    for ax in axes[len(picks):]:
        ax.axis("off")

    for i, (cls, p) in enumerate(picks):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im = im.resize(size)
                axes[i].imshow(np.array(im))
                axes[i].set_title(cls, fontsize=7)
                axes[i].axis("off")
        except Exception as e:
            axes[i].set_title("err", fontsize=7)
            axes[i].axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print("Saved sample grid to:", save_path)
    plt.show()
    plt.close(fig)
    return picks


def main(args):
    # decide which datasets to use
    show_orig = args.original or args.both
    show_bal = args.balanced or args.both

    datasets = []
    if show_orig:
        datasets.append(("original", ORIG_TRAIN, ORIG_VAL))
    if show_bal:
        datasets.append(("balanced", BAL_TRAIN, BAL_VAL))

    if not datasets:
        print("Nothing to visualize. Use --balanced, --original, or --both.")
        return

    # For multiple datasets show combined plot (original bars and balanced lines)
    if len(datasets) == 2:
        name_a, train_a, val_a = datasets[0]
        name_b, train_b, val_b = datasets[1]

        train_counts_a = count_images_per_class(train_a)
        val_counts_a = count_images_per_class(val_a)
        train_counts_b = count_images_per_class(train_b)
        val_counts_b = count_images_per_class(val_b)

        # save CSV for balanced specifically (useful)
        save_counts_csv(train_counts_b, val_counts_b, "counts_balanced_vs_original.csv")

        plot_counts_two(train_counts_a, val_counts_a, title_a=name_a,
                        train_counts_b=train_counts_b, val_counts_b=val_counts_b, title_b=name_b,
                        save_path=OUT_DIR / "counts_balanced_vs_original.png", figsize=(20,6))

        print("\nOriginal image size stats (sampled):")
        image_size_stats(train_a)
        print("\nBalanced image size stats (sampled):")
        image_size_stats(train_b)

        print("\nCreating a sample image grid from the balanced train set...")
        sample_images_grid(train_b, n_images=25, save_path=OUT_DIR / "samples_balanced.png")

    else:
        # single dataset case
        name, train_d, val_d = datasets[0]
        train_counts = count_images_per_class(train_d)
        val_counts = count_images_per_class(val_d)

        # print summary
        print(f"Dataset: {name}")
        print("Number of classes (train):", len(train_counts))
        print("Number of classes (val):", len(val_counts))

        # save CSV
        csv_name = f"counts_{name}.csv"
        save_counts_csv(train_counts, val_counts, csv_name)

        # plot
        plot_counts_two(train_counts, val_counts, title_a=name,
                        save_path=OUT_DIR / f"counts_{name}.png", figsize=(18,6))

        # stats
        print("\nImage size stats (train sample):")
        image_size_stats(train_d)

        # sample grid
        print("\nCreating sample image grid from:", train_d)
        sample_images_grid(train_d, n_images=25, save_path=OUT_DIR / f"samples_{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize dataset counts and samples.")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--balanced", action="store_true", help="Use processed_data/train_balanced & val_balanced")
    group.add_argument("--original", action="store_true", help="Use processed_data/train & val")
    group.add_argument("--both", action="store_true", help="Show original + balanced together")
    args = parser.parse_args()
    main(args)
