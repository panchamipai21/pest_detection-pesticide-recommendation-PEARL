import json, os, numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "efficientnet_light_final.keras"
VAL_DIR = ROOT / "processed_data" / "val_balanced"   # or 'val' if not using val_balanced
OUT = ROOT / "debug_misclassified_all"
OUT.mkdir(exist_ok=True)
IMG_SIZE = (224,224)
BATCH = 32

print("Loading model...")
model = load_model(MODEL, compile=False)

# data generator
datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
gen = datagen.flow_from_directory(
    str(VAL_DIR),
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="categorical",
    shuffle=False
)

preds = model.predict(gen, verbose=1)
y_pred = np.argmax(preds, axis=1)
y_true = gen.classes

labels = {v:k for k,v in gen.class_indices.items()}  # index→class_name

print("\nCollecting misclassified samples for ALL classes…\n")

for class_idx, class_name in labels.items():

    # find where true label = this class AND predicted != correct
    indices = np.where((y_true == class_idx) & (y_pred != class_idx))[0]
    print(f"{class_name}: {len(indices)} misclassified")

    # make folder
    out_dir = OUT / class_name
    out_dir.mkdir(exist_ok=True)

    # save first 20 misclassified samples
    saved = 0
    for idx in indices[:20]:
        src_path = Path(gen.filepaths[idx])
        dst_path = out_dir / f"mis_{saved}_{src_path.name}"
        try:
            img = Image.open(src_path)
            img.save(dst_path)
            saved += 1
        except:
            pass

    print(f"  Saved {saved} samples to {out_dir}\n")
