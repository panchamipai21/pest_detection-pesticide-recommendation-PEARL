# src/plot_training_curves.py
"""
Plot training & validation curves for EfficientNet light model.

Reads:
    models/history_stage1.json
    models/history_stage2.json  (optional)

Outputs:
    models/training_curves.png
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT / "models"
OUT_PATH = MODEL_DIR / "training_curves.png"

def load_history_json(path: Path):
    if not path.exists():
        print(f"[WARN] History file not found: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def merge_histories(h1, h2):
    """Merge stage1 + stage2 history dicts into a single dict."""
    if h1 is None and h2 is None:
        return None

    merged = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}

    for h in [h1, h2]:
        if h is None:
            continue
        # keys might be str -> list
        for k in merged.keys():
            if k in h:
                merged[k].extend(h[k])

    return merged

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    h1 = load_history_json(MODEL_DIR / "history_stage1.json")
    h2 = load_history_json(MODEL_DIR / "history_stage2.json")

    merged = merge_histories(h1, h2)
    if merged is None or len(merged["accuracy"]) == 0:
        print("No history data found. Make sure you trained with history saving enabled.")
        return

    epochs = range(1, len(merged["accuracy"]) + 1)

    # If both stages present, mark split
    stage1_len = len(h1["accuracy"]) if h1 is not None and "accuracy" in h1 else 0

    plt.figure(figsize=(12, 5))

    # --- Accuracy ---
    plt.subplot(1, 2, 1)
    plt.plot(epochs, merged["accuracy"], label="Train Accuracy")
    plt.plot(epochs, merged["val_accuracy"], label="Val Accuracy")
    if stage1_len > 0 and stage1_len < len(epochs):
        plt.axvline(stage1_len + 0.5, color="gray", linestyle="--", alpha=0.6,
                    label="Start Fine-tuning")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    # --- Loss ---
    plt.subplot(1, 2, 2)
    plt.plot(epochs, merged["loss"], label="Train Loss")
    plt.plot(epochs, merged["val_loss"], label="Val Loss")
    if stage1_len > 0 and stage1_len < len(epochs):
        plt.axvline(stage1_len + 0.5, color="gray", linestyle="--", alpha=0.6,
                    label="Start Fine-tuning")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300)
    print(f"Saved training curves to: {OUT_PATH}")

if __name__ == "__main__":
    main()
