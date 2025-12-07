# src/balance_dataset.py
"""
Balance dataset into processed_data/train_balanced and processed_data/val_balanced.
- Copies sampled images for classes that exceed TARGET.
- Augments classes that are below TARGET to reach TARGET.
- Keeps original processed_data/train and processed_data/val intact.
- Augmented images saved with DPI = (300,300).
"""

import os
import random
import time
import shutil
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from PIL import Image, UnidentifiedImageError

PROJECT = Path(__file__).resolve().parents[1]
TRAIN_SRC = PROJECT / "processed_data" / "train"
VAL_SRC = PROJECT / "processed_data" / "val"
TRAIN_DST = PROJECT / "processed_data" / "train_balanced"
VAL_DST = PROJECT / "processed_data" / "val_balanced"

TARGET = 500          # desired images per class for train
VAL_TARGET = int(TARGET * 0.2)  # e.g., 100 for TARGET=500
DPI = (300, 300)

# augmentation settings (conservative, robust)
augmenter = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.1,
    zoom_range=0.15,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)

def ensure_dirs():
    TRAIN_DST.mkdir(parents=True, exist_ok=True)
    VAL_DST.mkdir(parents=True, exist_ok=True)

def list_classes(src_dir):
    if not src_dir.exists():
        return []
    return sorted([d.name for d in src_dir.iterdir() if d.is_dir()])

def copy_sample(src_paths, dst_dir, n):
    """
    Copy n files randomly from src_paths into dst_dir.
    src_paths: list of Path
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    if len(src_paths) <= n:
        for p in src_paths:
            shutil.copy2(p, dst_dir / p.name)
        return
    sampled = random.sample(src_paths, n)
    for p in sampled:
        shutil.copy2(p, dst_dir / p.name)

def save_with_dpi(pil_img, dst_path):
    try:
        pil_img = pil_img.convert("RGB")
        pil_img.save(dst_path, format="JPEG", quality=90, dpi=DPI)
        return True
    except Exception:
        return False

def augment_to_target(existing_paths, dst_dir, current_count, target):
    """
    existing_paths: list of Path to use as seeds.
    dst_dir: Path where to save augmented images (must exist)
    current_count: number of images already in dst_dir
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not existing_paths:
        print(f"  No source images available for augmentation in {dst_dir}. Skipping.")
        return

    idx = current_count
    i = 0
    # We'll loop over seeds and generate one image per seed per iteration
    while idx < target:
        seed = existing_paths[i % len(existing_paths)]
        try:
            pil_img = load_img(seed)  # PIL image
            x = img_to_array(pil_img)
            x = x.reshape((1,) + x.shape)
            # generate exactly one augmented image and save to a temp file first
            for batch in augmenter.flow(x, batch_size=1, save_to_dir=str(dst_dir),
                                       save_prefix="aug", save_format="jpg"):
                break
            # small wait for FS
            time.sleep(0.01)
            # find most recently created file in dst_dir
            files = sorted([p for p in dst_dir.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")],
                           key=lambda p: p.stat().st_mtime)
            if not files:
                # fallback: directly create new filename
                new_name = f"aug_{idx:05d}.jpg"
                new_path = dst_dir / new_name
                ok = save_with_dpi(pil_img, new_path)
                if ok:
                    idx += 1
                else:
                    # skip this seed if save failed
                    pass
            else:
                newest = files[-1]
                # re-open and re-save with DPI (to ensure correct DPI metadata)
                try:
                    with Image.open(newest) as im:
                        ok = save_with_dpi(im, newest)
                    if ok:
                        idx += 1
                except Exception:
                    # if re-save failed, remove file and continue
                    try:
                        newest.unlink()
                    except:
                        pass
        except (UnidentifiedImageError, OSError) as e:
            # corrupt seed -> remove from list and continue
            try:
                existing_paths.remove(seed)
            except:
                pass
            if not existing_paths:
                print("  No valid seeds left for augmentation.")
                return
        i += 1

def make_train_balanced(target=TARGET, val_target=VAL_TARGET):
    classes = list_classes(TRAIN_SRC)
    if not classes:
        print("No classes found in", TRAIN_SRC)
        return
    print("Classes to balance:", len(classes))
    for cls in classes:
        print(f"\nProcessing class: {cls}")
        src_cls_dir = TRAIN_SRC / cls
        dst_cls_dir = TRAIN_DST / cls
        dst_cls_dir.mkdir(parents=True, exist_ok=True)

        src_paths = sorted([p for p in src_cls_dir.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])

        # If src has already more than target, sample target to dst
        if len(src_paths) >= target:
            print(f"  Source has {len(src_paths)} >= {target}. Sampling {target} images.")
            copy_sample(src_paths, dst_cls_dir, target)
        else:
            # copy all existing first
            print(f"  Source has {len(src_paths)} < {target}. Copying all and will augment.")
            for p in src_paths:
                shutil.copy2(p, dst_cls_dir / p.name)
            # now augment to reach target using the dst images as seeds
            existing = sorted([p for p in dst_cls_dir.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])
            current_count = len(existing)
            print(f"  Current: {current_count}. Augmenting to {target} ...")
            augment_to_target(existing, dst_cls_dir, current_count, target)
            print(f"  After augmentation: {len(list(dst_cls_dir.iterdir()))}")

def make_val_balanced(val_target=VAL_TARGET):
    classes = list_classes(TRAIN_SRC)
    for cls in classes:
        print(f"\nProcessing val for class: {cls}")
        src_val_dir = VAL_SRC / cls
        dst_val_dir = VAL_DST / cls
        dst_val_dir.mkdir(parents=True, exist_ok=True)

        src_val_paths = []
        if src_val_dir.exists():
            src_val_paths = sorted([p for p in src_val_dir.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])

        # If we have enough val images already, sample from them
        if len(src_val_paths) >= val_target:
            print(f"  Val source has {len(src_val_paths)} >= {val_target}. Sampling.")
            copy_sample(src_val_paths, dst_val_dir, val_target)
            continue

        # If insufficient, take existing val first
        if src_val_paths:
            for p in src_val_paths:
                shutil.copy2(p, dst_val_dir / p.name)

        # If still insufficient, sample from balanced train for class (without removing)
        need = val_target - len([f for f in dst_val_dir.iterdir() if f.suffix.lower() in (".jpg",".jpeg",".png")])
        if need <= 0:
            print(f"  Final val count: {len(list(dst_val_dir.iterdir()))}")
            continue

        train_balanced_cls = TRAIN_DST / cls
        train_paths = sorted([p for p in train_balanced_cls.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])
        if not train_paths:
            print(f"  No images found in train_balanced for class {cls} to fill val. (This should not happen)")
            continue

        # Sample "need" images from train_balanced and copy to val_balanced
        print(f"  Need {need} more val images; sampling from train_balanced.")
        copy_sample(train_paths, dst_val_dir, need)
        print(f"  Final val count: {len(list(dst_val_dir.iterdir()))}")

def main():
    random.seed(42)
    ensure_dirs()
    make_train_balanced(TARGET, VAL_TARGET)
    make_val_balanced(VAL_TARGET)
    print("\nBalancing complete.")
    # final counts
    print("\nFinal TRAIN_BALANCED counts:")
    for cls in sorted([d.name for d in TRAIN_DST.iterdir() if d.is_dir()]):
        cnt = len([p for p in (TRAIN_DST/cls).iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])
        print(f"  {cls}: {cnt}")
    print("\nFinal VAL_BALANCED counts:")
    for cls in sorted([d.name for d in VAL_DST.iterdir() if d.is_dir()]):
        cnt = len([p for p in (VAL_DST/cls).iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])
        print(f"  {cls}: {cnt}")

if __name__ == "__main__":
    main()
