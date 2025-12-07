# scripts/build_class_mapping.py
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "processed_data" / "train"
OUT = PROJECT_ROOT / "processed_data" / "class_mapping.json"

if not TRAIN_DIR.exists():
    raise SystemExit("Processed train directory not found: " + str(TRAIN_DIR))

# Keras flow_from_directory sorts class names alphabetically (unless shuffle/class_mode changes). 
# To be safe, we will sort folder names and assign indices accordingly.
classes = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])
mapping = {name: idx for idx, name in enumerate(classes)}

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(mapping, f, indent=2, ensure_ascii=False)

print(f"Wrote {OUT} with {len(mapping)} classes.")
for k, v in mapping.items():
    print(f"{v}: {k}")
