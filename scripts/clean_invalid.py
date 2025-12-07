# scripts/clean_invalid.py
from pathlib import Path
from PIL import Image, UnidentifiedImageError

BASE = Path("processed_data")
for sub in ["images","train","val"]:
    root = BASE / sub
    if not root.exists():
        continue
    for cls in root.iterdir():
        if not cls.is_dir():
            continue
        for img in list(cls.iterdir()):
            try:
                with Image.open(img) as im:
                    im.verify()
            except (UnidentifiedImageError, OSError):
                print("Removing invalid:", img)
                try:
                    img.unlink()
                except:
                    pass
print("Cleanup done.")
