# src/evaluate.py
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix

PROJECT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT / "models" / "efficientnet_light_final.keras"
VAL_DIR = PROJECT / "processed_data" / "val_balanced"   # or "val" if you used that
OUT_DIR = PROJECT / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH = 32
IMG_SIZE = (224, 224)

def build_val_generator():
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    return val_datagen.flow_from_directory(
        str(VAL_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH,
        class_mode="categorical",
        shuffle=False
    )

def plot_and_save_confusion(cm, labels, out_path, title="Confusion Matrix (val)", cmap="Blues", annotate=True, fmt='d'):
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=annotate, fmt=fmt, cmap=cmap, xticklabels=labels, yticklabels=labels, cbar=True,
                annot_kws={"size": 8})
    plt.title(title)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = load_model(MODEL_PATH, compile=False)
    val_gen = build_val_generator()

    print("Predicting on validation set...")
    preds = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes
    class_indices = val_gen.class_indices
    inv_map = {v: k for k, v in class_indices.items()}
    labels = [inv_map[i] for i in range(len(inv_map))]

    # Classification report
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))

    with open(OUT_DIR / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved classification report to", OUT_DIR / "classification_report.json")

    # Confusion matrix (counts)
    cm = confusion_matrix(y_true, y_pred)

    # 1) Raw counts annotated
    plot_and_save_confusion(
        cm,
        labels,
        OUT_DIR / "confusion_matrix_val_counts.png",
        title="Confusion Matrix (raw counts)",
        annotate=True,
        fmt='d'
    )

    # 2) Normalized by true class (rows sum to 1) -> percentages
    with np.errstate(all='ignore'):
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, where=(row_sums != 0))
    cm_percent = cm_norm * 100.0

    plot_and_save_confusion(
        cm_percent,
        labels,
        OUT_DIR / "confusion_matrix_val_percent.png",
        title="Confusion Matrix (normalized by true class) — % per true class",
        annotate=True,
        fmt='.1f'
    )

if __name__ == "__main__":
    main()
