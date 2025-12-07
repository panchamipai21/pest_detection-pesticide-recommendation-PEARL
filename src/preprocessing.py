# src/preprocessing.py
import os
import json
import shutil
import random
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

# === CONFIG ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "processed_data"
IMAGE_SIZE = (224, 224)
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42
DPI = (300, 300)

# === YOUR EXACT 33 COLAB CLASSES ===
WHITELIST_33 = [
    "maize streak virus",
    "tomato leaf curl",
    "cashew leaf miner",
    "cashew gumosis",
    "cassava mosaic",
    "tomato healthy",
    "maize healthy",
    "beetle",
    "tomato leaf blight",
    "tomato verticulium wilt",
    "tomato septoria leaf spot",
    "cashew red rust",
    "cassava brown spot",
    "maize grasshoper",
    "maize leaf spot",
    "armyworm",
    "maize leaf blight",
    "mite",
    "cassava healthy",
    "cashew anthracnose",
    "cashew healthy",
    "cassava bacterial blight",
    "moth",
    "weevil",
    "earthworms",
    "grasshopper",
    "catterpillar",
    "bees",
    "slug",
    "ants",
    "snail",
    "wasp",
    "earwig"
]

# Normalize whitelist
WHITELIST_33 = [w.lower().strip() for w in WHITELIST_33]

# Fix common typos / variants
SYN_MAP = {
    "caterpillar": "catterpillar",
    "army worm": "armyworm",
    "grass hopper": "grasshopper",
    "maize grasshopper": "maize grasshoper",
    "earthworm": "earthworms",
}

def normalize(name: str):
    name = name.lower().strip().replace("_"," ").replace("-"," ")
    name = " ".join(name.split())
    return SYN_MAP.get(name, name)

def discover_raw_folders():
    if not RAW_DATA_DIR.exists():
        return []
    return [p for p in RAW_DATA_DIR.iterdir() if p.is_dir()]

def find_class_from_path(path_str: str):
    lp = path_str.lower()
    # direct contain match
    for c in WHITELIST_33:
        if c in lp:
            return c
    base = normalize(os.path.basename(path_str))
    if base in WHITELIST_33:
        return base
    return None

def save_image_with_dpi(src: Path, cls: str, idx: int):
    class_dir = OUT_DIR / "images" / cls
    class_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{cls.replace(' ','_')}_{idx:05d}.jpg"
    dst = class_dir / filename
    try:
        img = Image.open(src).convert("RGB")
        img = img.resize(IMAGE_SIZE)
        img.save(dst, format="JPEG", quality=90, dpi=DPI)
        return True
    except Exception:
        return False

def main():
    print("Starting preprocessing -> building 33-class processed_data with 300 DPI images.")
    # Remove old processed_data to start fresh
    if OUT_DIR.exists():
        print("Removing previous processed_data folder...")
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)

    raw_dirs = discover_raw_folders()
    if not raw_dirs:
        print("No raw data folders found under", RAW_DATA_DIR)
        return
    print("Found raw data folders:", raw_dirs)

    # Gather candidate files that map to the 33-class whitelist
    tasks = []
    for rd in raw_dirs:
        for root, _, files in os.walk(rd):
            cls = find_class_from_path(root)
            if not cls:
                continue
            for f in files:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    tasks.append((Path(root) / f, cls))
    print(f"Total candidate images for whitelist: {len(tasks)}")

    # Process sequentially (safe, deterministic)
    counters = {c:0 for c in WHITELIST_33}
    processed = 0
    skipped = 0
    for src, cls in tasks:
        ok = save_image_with_dpi(src, cls, counters[cls])
        if ok:
            counters[cls] += 1
            processed += 1
        else:
            skipped += 1

    print(f"Processed: {processed}, Skipped (corrupt): {skipped}")

    # Train/Val split
    random.seed(RANDOM_SEED)
    for cls in WHITELIST_33:
        cls_dir = OUT_DIR / "images" / cls
        if not cls_dir.exists():
            print(f"Warning: no images for class {cls}")
            continue
        imgs = [img.name for img in cls_dir.iterdir() if img.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if not imgs:
            continue
        train, val = train_test_split(imgs, test_size=1-TRAIN_SPLIT, random_state=RANDOM_SEED)
        train_dir = OUT_DIR / "train" / cls
        val_dir = OUT_DIR / "val" / cls
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)
        for img in train:
            shutil.copy2(cls_dir / img, train_dir / img)
        for img in val:
            shutil.copy2(cls_dir / img, val_dir / img)
        print(f"{cls}: {len(train)} train, {len(val)} val")

    # Save mapping
    mapping = {name:i for i, name in enumerate(WHITELIST_33)}
    with open(OUT_DIR / "class_mapping.json","w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    print("Saved class mapping with", len(mapping), "classes.")
    print("Preprocessing finished.")

if __name__ == "__main__":
    main()
