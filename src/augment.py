# src/augment.py
"""
Robust augmentation script for processed_data/train.

Behavior:
- For each class folder in processed_data/train:
  - If current_count >= TARGET_COUNT: skip
  - Else: generate augmented images until class has TARGET_COUNT
- Augmented images are saved to the same class folder, then re-saved with DPI=(300,300)
- Safe to re-run (idempotent)
"""

import os
import time
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from PIL import Image, UnidentifiedImageError
import shutil
import math

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "processed_data" / "train"
TARGET_COUNT = 500       # set desired images per class
DPI = (300, 300)
SLEEP_AFTER_SAVE = 0.02  # increase slightly if filesystem is slow

augmenter = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.10,
    zoom_range=0.15,
    brightness_range=[0.85, 1.15],
    channel_shift_range=10,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest'
)

def list_image_files(folder: Path):
    if not folder.exists(): 
        return []
    return [p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]

def re_save_with_dpi(path: Path):
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.save(path, format="JPEG", quality=90, dpi=DPI)
        return True
    except Exception:
        return False

def augment_class(pest_class: str, target_count: int = TARGET_COUNT):
    class_path = TRAIN_DIR / pest_class
    if not class_path.exists():
        print(f"[SKIP] Class folder not found: {class_path}")
        return

    # initial listing
    seed_paths = list_image_files(class_path)
    n_current = len(seed_paths)
    if n_current == 0:
        print(f"[SKIP] No images found for {pest_class}")
        return
    if n_current >= target_count:
        print(f"[OK] {pest_class}: {n_current} images (>= {target_count}) — skipping augmentation")
        return

    print(f"[AUG] {pest_class}: {n_current} -> {target_count}")

    # We'll use existing files as seeds (including newly created ones)
    idx = n_current
    seed_index = 0
    attempts = 0
    max_attempts = (target_count - n_current) * 10  # safety to avoid infinite loop

    while idx < target_count and attempts < max_attempts:
        # refresh seed list in case we added images in previous iterations
        seed_paths = list_image_files(class_path)
        if not seed_paths:
            print(f"  No valid seed images left for {pest_class}. Stopping.")
            break

        seed = seed_paths[seed_index % len(seed_paths)]
        try:
            # load seed and produce one augmented image
            pil_img = load_img(seed)
            x = img_to_array(pil_img)
            x = x.reshape((1,) + x.shape)  # (1, h, w, c)

            # record files before
            before = set(os.listdir(class_path))
            # generate one image (saved by flow into class_path)
            for batch in augmenter.flow(x, batch_size=1, save_to_dir=str(class_path),
                                       save_prefix=f"aug_{pest_class}", save_format='jpg'):
                break

            # small wait for filesystem
            time.sleep(SLEEP_AFTER_SAVE)

            after = set(os.listdir(class_path))
            new_files = sorted(list(after - before))
            # find the new image(s) and re-save with DPI
            new_added = 0
            for nf in new_files:
                nf_path = class_path / nf
                if not nf_path.exists():
                    continue
                ok = re_save_with_dpi(nf_path)
                if ok:
                    new_added += 1
                    idx += 1
                else:
                    # remove corrupt/unwritable file
                    try:
                        nf_path.unlink()
                    except:
                        pass

            # progress print every 50 added images or if stuck
            if idx % 50 == 0 or new_added == 0:
                print(f"  {pest_class}: currently {idx}/{target_count}")

            # advance to next seed
            seed_index += 1
            attempts += 1

        except (UnidentifiedImageError, OSError) as e:
            # seed image is corrupt; remove it from seed list (do not delete file, just skip)
            print(f"  [WARN] skipping corrupt seed {seed} -> {e}")
            # physically attempt to delete problematic seed if it's indeed unreadable
            try:
                seed.unlink()
                print(f"  [CLEAN] removed corrupt seed {seed}")
            except Exception:
                pass
            seed_index += 1
            attempts += 1

    if idx >= target_count:
        print(f"[DONE] {pest_class}: reached {idx} images")
    else:
        print(f"[STOP] {pest_class}: stopped at {idx} images after {attempts} attempts (target {target_count})")

def main():
    if not TRAIN_DIR.exists():
        print("Train dir not found. Run preprocessing first.")
        return

    classes = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])
    print("Classes found:", len(classes))
    for cls in classes:
        augment_class(cls, TARGET_COUNT)

    print("Augmentation run finished.")

if __name__ == "__main__":
    main()
