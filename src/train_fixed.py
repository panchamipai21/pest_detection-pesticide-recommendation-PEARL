# src/train_efficientnet_light.py
"""
EfficientNetB0 (light) training script with history + training curves.

- Stage-1: train head with backbone frozen (DEFAULT: 10 epochs)
- Stage-2: unfreeze last UNFREEZE_LAYERS of backbone and fine-tune (DEFAULT: 15 epochs)
- Total default epochs = 25

Saves:
- models/efficientnet_light_best.keras
- models/efficientnet_light_final.keras
- models/history_stage1.json
- models/history_stage2.json
- models/training_curves.png  (accuracy + loss graph)

Usage:
    cd C:\pest-detection-recom
    venv\Scripts\activate
    python src\train_efficientnet_light.py
"""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

# use non-interactive backend so PNG can be saved without opening a window
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------- CONFIG -----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "processed_data" / "train_balanced"
VAL_DIR   = PROJECT_ROOT / "processed_data" / "val_balanced"
CLASS_MAP = PROJECT_ROOT / "processed_data" / "class_mapping.json"

IMG_SIZE = (224, 224)         # EfficientNetB0 default
BATCH_SIZE = 16               # small to reduce CPU/memory load
STAGE1_EPOCHS = 10            # frozen backbone
STAGE2_EPOCHS = 15            # fine-tune last layers
UNFREEZE_LAYERS = 30          # number of backbone layers to unfreeze in stage2

MODEL_DIR = PROJECT_ROOT / "models"
CKPT_PATH = MODEL_DIR / "efficientnet_light_best.keras"
FINAL_MODEL_PATH = MODEL_DIR / "efficientnet_light_final.keras"
HIST1_PATH = MODEL_DIR / "history_stage1.json"
HIST2_PATH = MODEL_DIR / "history_stage2.json"
CURVE_PATH = MODEL_DIR / "training_curves.png"
# ------------------------------------------


def load_class_mapping():
    if not CLASS_MAP.exists():
        raise FileNotFoundError(f"Missing class mapping: {CLASS_MAP}")
    with open(CLASS_MAP, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    return mapping


def build_generators(img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.12,
        height_shift_range=0.12,
        zoom_range=0.12,
        horizontal_flip=True,
        vertical_flip=True,
    )
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_gen = train_datagen.flow_from_directory(
        str(TRAIN_DIR),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )
    val_gen = val_datagen.flow_from_directory(
        str(VAL_DIR),
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen


def build_model(num_classes, input_shape=(224, 224, 3)):
    # Backbone
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling="avg",
    )
    base.trainable = False  # freeze initially

    # Diamond-lite head (same idea as your old one)
    x = base.output
    x = layers.Dropout(0.35, name="dropout_head_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_proj_128")(x)
    x = layers.Dropout(0.30, name="dropout_head_2")(x)
    x = layers.Dense(64, activation="relu", name="dense_bottleneck_64")(x)
    x = layers.Dropout(0.25, name="dropout_head_3")(x)
    x = layers.Dense(96, activation="relu", name="dense_expand_96")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="preds")(x)

    model = models.Model(inputs=base.input, outputs=outputs, name="EffNetB0_DiamondLite")
    return model, base


def compile_model(model, lr=1e-3):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def save_history(history, path: Path):
    """Save Keras History.history dict as JSON."""
    if history is None:
        return
    data = history.history if hasattr(history, "history") else history
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved training history to {path}")


def stage1_train(model, train_gen, val_gen, epochs=STAGE1_EPOCHS):
    print("\n=== Stage 1: training head with backbone FROZEN ===")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    compile_model(model, lr=1e-3)

    cb = [
        callbacks.ModelCheckpoint(
            str(CKPT_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            verbose=1,
            min_lr=1e-6,
        ),
    ]
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=cb,
    )
    return history


def unfreeze_for_finetune(base_model, unfreeze_last_n=UNFREEZE_LAYERS):
    # base_model is the EfficientNet Model instance
    print(f"\nUnfreezing last {unfreeze_last_n} layers of the backbone for fine-tuning...")
    total = len(base_model.layers)
    if unfreeze_last_n <= 0:
        print("UNFREEZE_LAYERS <= 0 -> keeping backbone frozen.")
        return

    for i, layer in enumerate(base_model.layers):
        if i < total - unfreeze_last_n:
            layer.trainable = False
        else:
            layer.trainable = True

    trainable_count = sum(1 for l in base_model.layers if l.trainable)
    print(f"Backbone trainable layers: {trainable_count} / {total}")


def stage2_finetune(model, base_model, train_gen, val_gen, epochs=STAGE2_EPOCHS):
    # unfreeze last layers
    unfreeze_for_finetune(base_model, UNFREEZE_LAYERS)
    # compile with lower lr
    compile_model(model, lr=1e-4)
    cb = [
        callbacks.ModelCheckpoint(
            str(CKPT_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            verbose=1,
            min_lr=5e-7,
        ),
    ]
    print("\n=== Stage 2: fine-tuning ===")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=cb,
    )
    return history


def save_final_model(model):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(FINAL_MODEL_PATH))
    print("\nSaved final model to:", FINAL_MODEL_PATH)


def plot_training_curves(hist1_dict, hist2_dict=None, out_path: Path = CURVE_PATH):
    """
    Plot train/val accuracy and loss across both stages and save as PNG.
    """
    if hist1_dict is None:
        print("No history for stage 1 – skipping curve plot.")
        return

    acc1 = hist1_dict.get("accuracy", [])
    val_acc1 = hist1_dict.get("val_accuracy", [])
    loss1 = hist1_dict.get("loss", [])
    val_loss1 = hist1_dict.get("val_loss", [])

    acc2 = val_acc2 = loss2 = val_loss2 = []
    if hist2_dict is not None:
        acc2 = hist2_dict.get("accuracy", [])
        val_acc2 = hist2_dict.get("val_accuracy", [])
        loss2 = hist2_dict.get("loss", [])
        val_loss2 = hist2_dict.get("val_loss", [])

    epochs1 = list(range(1, len(acc1) + 1))
    epochs2 = list(range(len(acc1) + 1, len(acc1) + len(acc2) + 1))

    plt.figure(figsize=(12, 5))

    # ---- Accuracy subplot ----
    plt.subplot(1, 2, 1)
    if acc1:
        plt.plot(epochs1, acc1, label="Train Acc (Stage 1)")
    if val_acc1:
        plt.plot(epochs1, val_acc1, label="Val Acc (Stage 1)")
    if acc2:
        plt.plot(epochs2, acc2, label="Train Acc (Stage 2)")
    if val_acc2:
        plt.plot(epochs2, val_acc2, label="Val Acc (Stage 2)")
    if acc1 and acc2:
        plt.axvline(x=len(acc1) + 0.5, linestyle="--", color="gray", label="Unfreeze point")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # ---- Loss subplot ----
    plt.subplot(1, 2, 2)
    if loss1:
        plt.plot(epochs1, loss1, label="Train Loss (Stage 1)")
    if val_loss1:
        plt.plot(epochs1, val_loss1, label="Val Loss (Stage 1)")
    if loss2:
        plt.plot(epochs2, loss2, label="Train Loss (Stage 2)")
    if val_loss2:
        plt.plot(epochs2, val_loss2, label="Val Loss (Stage 2)")
    if loss1 and loss2:
        plt.axvline(x=len(loss1) + 0.5, linestyle="--", color="gray", label="Unfreeze point")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    print(f"Saved training curves to: {out_path}")


def main():
    # checks
    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        raise SystemExit(
            f"Balanced dataset folders not found.\nExpected:\n {TRAIN_DIR}\n {VAL_DIR}\n"
            "Run preprocess/augment/balance first."
        )

    class_map = load_class_mapping()
    num_classes = len(class_map)
    print("Num classes:", num_classes)
    print("Batch size:", BATCH_SIZE, "Image size:", IMG_SIZE)

    train_gen, val_gen = build_generators(img_size=IMG_SIZE, batch_size=BATCH_SIZE)

    model, base = build_model(num_classes, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    print("\nModel summary (top lines):")
    model.summary()

    # Stage 1
    hist1 = stage1_train(model, train_gen, val_gen, epochs=STAGE1_EPOCHS)
    save_history(hist1, HIST1_PATH)

    # Stage 2
    hist2 = None
    if STAGE2_EPOCHS > 0:
        hist2 = stage2_finetune(model, base, train_gen, val_gen, epochs=STAGE2_EPOCHS)
        save_history(hist2, HIST2_PATH)

    # Save final model
    save_final_model(model)

    # Plot curves for PPT
    h1_dict = hist1.history if hist1 is not None else None
    h2_dict = hist2.history if hist2 is not None else None
    plot_training_curves(h1_dict, h2_dict, CURVE_PATH)


if __name__ == "__main__":
    main()
